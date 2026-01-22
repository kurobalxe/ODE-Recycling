import warnings
import numpy as np
import random
import queue
import copy

ALL_LETTERS = "\n !\"&'(),-.0123456789:;>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz}"


class Client:
    def __init__(self, client_id, group=None, dataset=None, train_data={'x': [], 'y': []}, eval_data={'x': [], 'y': []}, \
                 model=None, choosing_method='FIFO', buffer_size=20, num_rounds=1000,
                 recycle_size=None, alpha=0.5, projection_threshold=0.0, manage_frequency=5):
        self._model = model
        self.id = client_id  # integer
        self.group = group
        self.train_data = train_data
        self.eval_data = eval_data
        self.choosing_method = choosing_method
        self.buffer_size = buffer_size
        self.num_rounds = num_rounds
        self.rng = model.rng  # use random number generator of the model
        self.last_participate_round = -1
        self.distributed_labels = None
        self.new_num_train_samples = self.num_train_samples
        self.dataset = dataset

        # ============ 回收机制参数初始化 ============
        # 回收缓存区
        self.recycle_buffer = []  # 存储回收的数据项
        self.recycle_buffer_size = recycle_size if recycle_size is not None else int(buffer_size * 1.5)

        # 回收机制参数
        self.alpha = alpha  # 余弦相似度权重系数
        self.projection_increase_threshold = projection_threshold  # 投影增长阈值
        self.recycle_manage_frequency = manage_frequency  # 回收区管理频率

        # 梯度缓存（避免重复计算）
        self.sample_gradients_cache = {}  # idx -> gradient
        self.sample_projections_cache = {}  # idx -> projection

        # 回收统计数据
        self.recycle_stats = {
            'total_entered': 0,
            'total_promoted': 0,
            'total_evicted': 0,
            'projection_increases': []
        }

        # 新样本计数器（用于g'更新）
        self.new_samples_received = 0
        self.g_prime = None
        # ============ 回收机制参数初始化结束 ============

        if self.choosing_method in ['Estimation', 'Coor+Estimation1', 'Coor+Estimation2', 'Coor+Estimation2+Sim',
                                    'Estimation1', 'Estimation2', 'Estimation3', 'Coor+FIFO']:
            self.local_grad_sum = 0
            self.local_grad_cnt = 0
            self.local_grad = 0.0  # local gradient estimator
            self.last_local_grad = 0  # last local gradient estimator

        # set data stream speed
        if self.dataset == 'synthetic':
            self.speed = self.num_train_samples / 400
        elif self.dataset == 'CIFAR':
            self.speed = self.num_train_samples / 300
        elif self.dataset == 'CIFAR100':
            self.speed = self.num_train_samples / 300
        elif self.dataset == 'CIFAR100-20':
            self.speed = self.num_train_samples / 300
        elif self.dataset == 'fashionmnist':
            # self.speed = self.num_train_samples / 80
            self.speed = self.num_train_samples / 500
        elif self.dataset == 'HAR':
            self.speed = self.num_train_samples / 50
        elif self.dataset == 'HARBOX':
            self.speed = self.num_train_samples / 10
        elif self.dataset == 'shakespeare':
            self.speed = self.num_train_samples / 100

    # ============ 回收机制辅助方法 ============

    def compute_projection(self, gradient, G_prime):
        """
        计算投影值 |<g(x), G'>|
        """
        projection = 0.0
        for i in range(len(gradient)):
            g_i = np.array(gradient[i].cpu())
            G_i = G_prime[i]
            projection += np.abs(np.sum(g_i * G_i))
        return projection

    def compute_cosine_similarity(self, gradient, G_prime):
        """
        计算余弦相似度 Cos(g(x), G')
        """
        # 将梯度展平为一维向量
        g_flat = np.concatenate([np.array(g.cpu()).flatten() for g in gradient])
        G_flat = np.concatenate([g.flatten() for g in G_prime])

        dot_product = np.dot(g_flat, G_flat)
        norm_g = np.linalg.norm(g_flat)
        norm_G = np.linalg.norm(G_flat)

        if norm_g == 0 or norm_G == 0:
            return 0.0
        return dot_product / (norm_g * norm_G)

    def compute_sample_importance(self, gradient, G_prime):
        """
        计算重要性 R(x) = |<g(x), G'>| + α * Cos(g(x), G')
        返回: (importance, projection, cosine_similarity)
        """
        projection = self.compute_projection(gradient, G_prime)
        cosine_sim = self.compute_cosine_similarity(gradient, G_prime)
        importance = projection + self.alpha * cosine_sim
        return importance, projection, cosine_sim

    def get_gradient_for_sample(self, idx, force_recompute=False):
        """
        获取样本的梯度（带缓存）
        """
        if idx not in self.sample_gradients_cache or force_recompute:
            grad = self.model.gradient(x=[self.train_data['x'][idx]],
                                       y=[self.train_data['y'][idx]])
            self.sample_gradients_cache[idx] = grad
        return self.sample_gradients_cache[idx]

    def add_to_recycle_buffer(self, idx, reason='淘汰'):
        """
        将样本添加到回收缓存区
        """
        # 避免重复添加
        if any(item['idx'] == idx for item in self.recycle_buffer):
            return

        # 获取梯度
        gradient = self.get_gradient_for_sample(idx)

        # 计算当前投影
        projection = self.compute_projection(gradient, self.global_grad)
        self.sample_projections_cache[idx] = projection

        # 创建回收项
        recycle_item = {
            'idx': idx,
            'gradient': gradient,
            'last_projection': projection,  # 进入回收区时的投影
            'current_projection': projection,  # 当前投影
            'importance': None,  # 重要性稍后计算
            'reason': reason,
            'enter_round': self.last_participate_round,
            'last_check_round': self.last_participate_round
        }

        self.recycle_buffer.append(recycle_item)
        self.recycle_stats['total_entered'] += 1

        # 调试输出
        if self.choosing_method in ['Dream', 'Coor+Dream']:
            print(f"[Client {self.id}] 样本 {idx} 进入回收区，原因: {reason}, 投影: {projection:.4f}")

    def manage_recycle_buffer(self, current_round):
        """
        管理回收缓存区（定期调用）
        1. 计算重要性R(x)
        2. 检查提升条件（投影增加）
        3. 删除重要性最低的数据（如果回收区满了）
        """
        if not self.recycle_buffer:
            return

        # 只在管理频率到达时执行
        if current_round % self.recycle_manage_frequency != 0:
            return

        # 调试输出
        if self.choosing_method in ['Dream', 'Coor+Dream']:
            print(f"[Client {self.id}] 开始管理回收区，当前大小: {len(self.recycle_buffer)}")

        # 步骤1：更新所有回收区数据的投影和重要性
        for item in self.recycle_buffer:
            idx = item['idx']
            # 重新计算梯度（因为模型可能已更新）
            item['gradient'] = self.get_gradient_for_sample(idx, force_recompute=True)

            # 重新计算投影
            current_proj = self.compute_projection(item['gradient'], self.global_grad)
            item['current_projection'] = current_proj

            # 计算重要性 R(x)
            importance, _, cosine_sim = self.compute_sample_importance(item['gradient'], self.global_grad)
            item['importance'] = importance
            item['cosine_similarity'] = cosine_sim
            item['last_check_round'] = current_round

            # 记录投影变化
            proj_increase = current_proj - item['last_projection']
            item['projection_increase'] = proj_increase

        # 步骤2：检查提升条件（投影是否增加）
        promoted_items = []
        for item in self.recycle_buffer:
            # 提升条件：当前投影 > 上次投影 × (1 + 阈值)
            if item['current_projection'] > item['last_projection'] * (1 + self.projection_increase_threshold):
                promoted_items.append(item)

        # 执行提升
        for item in promoted_items:
            if self.promote_from_recycle(item, current_round):
                self.recycle_buffer.remove(item)
                self.recycle_stats['total_promoted'] += 1
                self.recycle_stats['projection_increases'].append(
                    item['current_projection'] - item['last_projection']
                )

        # 步骤3：如果回收区满了，删除重要性最低的数据
        if len(self.recycle_buffer) > self.recycle_buffer_size:
            # 按重要性升序排序（重要性最低的在前面）
            self.recycle_buffer.sort(key=lambda x: x['importance'])

            # 计算需要删除的数量
            num_to_evict = len(self.recycle_buffer) - self.recycle_buffer_size

            for _ in range(num_to_evict):
                if self.recycle_buffer:
                    evicted_item = self.recycle_buffer.pop(0)
                    self.on_recycle_eviction(evicted_item, current_round)
                    self.recycle_stats['total_evicted'] += 1

        # 调试输出
        if self.choosing_method in ['Dream', 'Coor+Dream'] and promoted_items:
            print(
                f"[Client {self.id}] 回收区管理完成，提升 {len(promoted_items)} 个，当前大小: {len(self.recycle_buffer)}")

    def find_min_projection_in_buffer(self):
        """
        找到缓冲区中投影最小的样本
        返回：(idx, projection_value)
        """
        min_proj = float('inf')
        min_idx = -1

        for idx in self.buffer_idx:
            if idx in self.sample_projections_cache:
                proj = self.sample_projections_cache[idx]
                if proj < min_proj:
                    min_proj = proj
                    min_idx = idx

        return min_idx, min_proj

    def promote_from_recycle(self, recycle_item, current_round):
        """
        将数据从回收区提升回主存储
        返回：是否成功提升
        """
        idx = recycle_item['idx']

        # 检查是否已在缓冲区
        if idx in self.buffer_idx:
            return False

        # 获取当前缓冲区的最小投影样本
        min_proj_idx, min_proj_value = self.find_min_projection_in_buffer()

        if min_proj_idx == -1:  # 缓冲区为空或找不到最小投影
            return False

        # 提升条件：回收数据的投影 > 缓冲区最小投影
        current_proj = recycle_item['current_projection']

        if current_proj > min_proj_value:
            # 从缓冲区移除最小投影样本
            self.remove_from_buffer(min_proj_idx)

            # 将被替换的样本放入回收区
            self.add_to_recycle_buffer(min_proj_idx, reason='被提升样本替换')

            # 添加回收数据到缓冲区
            self.add_to_buffer(idx, current_proj)

            # 更新回收项的最后投影值
            recycle_item['last_projection'] = current_proj

            # 调试输出
            if self.choosing_method in ['Dream', 'Coor+Dream']:
                print(f"[Client {self.id}] 提升样本 {idx}: 投影 {current_proj:.4f} > 最小投影 {min_proj_value:.4f}")
            return True
        else:
            return False

    def remove_from_buffer(self, idx):
        """
        从缓冲区移除样本
        """
        if idx in self.buffer_idx:
            self.buffer_idx.remove(idx)

            # 清理缓存
            if idx in self.sample_gradients_cache:
                del self.sample_gradients_cache[idx]
            if idx in self.sample_projections_cache:
                del self.sample_projections_cache[idx]

    def add_to_buffer(self, idx, projection_value):
        """
        添加样本到缓冲区
        """
        if idx not in self.buffer_idx:
            self.buffer_idx.append(idx)
            self.sample_projections_cache[idx] = projection_value

    def on_recycle_eviction(self, recycle_item, current_round):
        """
        从回收区删除数据时的回调
        """
        idx = recycle_item['idx']

        # 调试输出
        if self.choosing_method in ['Dream', 'Coor+Dream']:
            print(f"[Client {self.id}] 从回收区删除样本 {idx}, "
                  f"重要性: {recycle_item['importance']:.4f}")

        # 清理缓存
        if idx in self.sample_gradients_cache:
            del self.sample_gradients_cache[idx]
        if idx in self.sample_projections_cache:
            del self.sample_projections_cache[idx]

    def compute_projection_value(self, gradient):
        """
        计算投影值的快捷方法（兼容原有代码）
        """
        return sum([np.sum(np.array(gradient[i].cpu()) * self.global_grad[i])
                    for i in range(len(gradient))])

    # ============ 回收机制辅助方法结束 ============

    def init_buffer(self):
        if self.choosing_method in ['Dream', 'Estimation', 'Estimation1', 'Estimation2', 'Estimation3']:
            # Fullfill the inial buffer
            self.buffer_idx = []
            self.buffer = queue.PriorityQueue()
            for i in range(self.num_train_samples - self.buffer_size, self.num_train_samples):
                val_idx = (-1e4, i)
                self.buffer.put(val_idx)
                self.buffer_idx.append(i)
        if self.choosing_method in ['Coor+Dream', 'Coor+Estimation1', 'Coor+Estimation2', 'Coor+Estimation2+Sim',
                                    'Coor+FIFO']:
            # distribute buffer to labels
            self.buffer_size2 = {y: int(self.buffer_size / len(self.distributed_labels.keys())) for y in
                                 self.distributed_labels.keys()}
            for y in self.distributed_labels.keys():
                if sum(self.buffer_size2.values()) == self.buffer_size:
                    break
                else:
                    self.buffer_size2[y] += 1
            self.buffer_size = self.buffer_size2
            # initiate buffer
            self.buffer = {}
            self.buffer_idx = []
            self.new_num_train_samples = 0.0
            for y in self.distributed_labels.keys():  # initiate buffer for each allocated label
                self.new_num_train_samples += self.distributed_labels[y] * self.buffer_size[
                    y]  # new weight for model aggregation
                self.buffer[y] = queue.PriorityQueue(self.buffer_size[y])

                if self.dataset == 'shakespeare':
                    i_list = np.where(self.train_data['y'] == ALL_LETTERS[y])[0]
                else:
                    i_list = np.where(self.train_data['y'] == y)[0]
                for i in i_list[-self.buffer_size[y]:]:
                    val_idx = (-1e4, i)
                    self.buffer[y].put(val_idx)
                    self.buffer_idx.append(i)

    def update_buffer(self, round):
        if round == 0:
            self.init_buffer()  # initiate buffer

        # 重置新样本计数器
        self.new_samples_received = 0

        '''=====================================     Dream     ================================================'''
        if self.choosing_method == 'Dream':
            rec = []
            # set model to current global model
            self.model.optimizer.set_params(self.model.optimizer.w)
            # update values of data in buffer
            self.buffer2 = queue.PriorityQueue()
            while self.buffer.qsize() != 0:
                (val, idx) = self.buffer.get()  # obtain stored data
                grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient
                # 使用缓存
                self.sample_gradients_cache[idx] = grad

                # val = sum([np.sum(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(-4, 0)])
                val = self.compute_projection_value(grad)
                # val = sum([np.mean(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(len(grad))])
                self.buffer2.put((val, idx))
                self.sample_projections_cache[idx] = val
            self.buffer = self.buffer2
            # receive new data
            for i in range(int(round * self.speed), int((round + 1) * self.speed)):
                idx = i % self.num_train_samples
                grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient
                # val = sum([np.sum(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(-4, 0)])
                val = self.compute_projection_value(grad)

                # 缓存梯度信息
                self.sample_gradients_cache[idx] = grad
                self.sample_projections_cache[idx] = val

                # val = sum([np.mean(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(len(grad))])
                new_val_idx = (val, idx)
                old_val_idx = self.buffer.get()

                # ============ 添加回收机制 ============
                if old_val_idx[0] <= new_val_idx[0]:
                    self.buffer.put(new_val_idx)
                    self.buffer_idx.remove(old_val_idx[1])
                    self.buffer_idx.append(new_val_idx[1])

                    # 将旧数据放入回收区
                    self.add_to_recycle_buffer(old_val_idx[1], reason='投影较低被新样本淘汰')
                else:
                    self.buffer.put(old_val_idx)
                    # 新数据直接放入回收区
                    self.add_to_recycle_buffer(idx, reason='投影不足未能进入缓冲区')

            # ============ 管理回收区 ============
            self.manage_recycle_buffer(round)

            self.data = {'x': [self.train_data['x'][i] for i in self.buffer_idx],
                         'y': [self.train_data['y'][i] for i in self.buffer_idx]}
            self.rec = rec

        '''=====================================     Estimation     ================================================'''
        if self.choosing_method in ['Estimation', 'Estimation1', 'Estimation2', 'Estimation3']:
            # set model to last received global model (w_on_last_update) instead of last locally updated model (w)
            self.model.optimizer.set_params(self.model.optimizer.w_on_last_update)
            # update values of data in buffer if participate in last round (receive a new global model)
            if self.last_participate_round == round - 1:
                self.buffer2 = queue.PriorityQueue()
                while self.buffer.qsize() != 0:
                    (val, idx) = self.buffer.get()  # obtain stored data
                    grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient
                    val = self.compute_projection_value(grad)

                    # 使用缓存
                    self.sample_gradients_cache[idx] = grad
                    self.sample_projections_cache[idx] = val

                    self.buffer2.put((val, idx))
                self.buffer = self.buffer2
            # receive new data
            for i in range(int(round * self.speed), int((round + 1) * self.speed)):
                idx = i % self.num_train_samples
                grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient
                val = self.compute_projection_value(grad)

                # 缓存梯度信息
                self.sample_gradients_cache[idx] = grad
                self.sample_projections_cache[idx] = val

                new_val_idx = (val, idx)
                old_val_idx = self.buffer.get()

                # ============ 添加回收机制 ============
                if old_val_idx[0] <= new_val_idx[0]:
                    self.buffer.put(new_val_idx)
                    self.buffer_idx.remove(old_val_idx[1])
                    self.buffer_idx.append(new_val_idx[1])

                    # 将旧数据放入回收区
                    self.add_to_recycle_buffer(old_val_idx[1], reason='投影较低被新样本淘汰')
                else:
                    self.buffer.put(old_val_idx)
                    # 新数据直接放入回收区
                    self.add_to_recycle_buffer(idx, reason='投影不足未能进入缓冲区')

                # update local gradient estimator
                if self.local_grad_cnt == 0:
                    self.local_grad_sum = [np.array(g.cpu()) for g in grad]
                    self.local_grad_cnt = 1
                else:
                    for i in range(len(grad)):
                        self.local_grad_sum[i] += np.array(grad[i].cpu())
                    self.local_grad_cnt += 1

            # ============ 管理回收区 ============
            self.manage_recycle_buffer(round)

            self.data = {'x': [self.train_data['x'][i] for i in self.buffer_idx],
                         'y': [self.train_data['y'][i] for i in self.buffer_idx]}

        '''=====================================   Coor+Dream   ================================================'''
        if self.choosing_method == 'Coor+Dream':
            # set moddel to current global model
            self.model.optimizer.set_params(self.model.optimizer.w)
            # update values of data in buffer
            for y in self.distributed_labels.keys():
                buffer2 = queue.PriorityQueue()
                while self.buffer[y].qsize() != 0:
                    (val, idx) = self.buffer[y].get()  # obtain stored data
                    grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient
                    # val = sum([np.sum(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(-4, 0)])
                    val = self.compute_projection_value(grad)

                    # 使用缓存
                    self.sample_gradients_cache[idx] = grad
                    self.sample_projections_cache[idx] = val

                    # val = sum([np.mean(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(len(grad))])
                    buffer2.put((val, idx))
                self.buffer[y] = buffer2
            # receive new data
            for i in range(int(round * self.speed), int((round + 1) * self.speed)):
                idx = i % self.num_train_samples
                y = self.train_data['y'][idx]
                if self.dataset == 'shakespeare':
                    y = ALL_LETTERS.find(y)
                if y not in self.distributed_labels.keys():
                    continue
                grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient
                # val = sum([np.sum(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(-4, 0)])
                val = self.compute_projection_value(grad)

                # 缓存梯度信息
                self.sample_gradients_cache[idx] = grad
                self.sample_projections_cache[idx] = val

                # val = sum([np.mean(np.array(grad[i].cpu()) * self.global_grad[i]) for i in range(len(grad))])
                new_val_idx = (val, idx)
                old_val_idx = self.buffer[y].get()

                # ============ 添加回收机制 ============
                if old_val_idx[0] <= new_val_idx[0]:
                    self.buffer[y].put(new_val_idx)
                    self.buffer_idx.remove(old_val_idx[1])
                    self.buffer_idx.append(new_val_idx[1])

                    # 将旧数据放入回收区
                    self.add_to_recycle_buffer(old_val_idx[1], reason='投影较低被新样本淘汰')
                else:
                    self.buffer[y].put(old_val_idx)
                    # 新数据直接放入回收区
                    self.add_to_recycle_buffer(idx, reason='投影不足未能进入缓冲区')

            # ============ 管理回收区 ============
            self.manage_recycle_buffer(round)

            self.data = {'x': [self.train_data['x'][i] for i in self.buffer_idx],
                         'y': [self.train_data['y'][i] for i in self.buffer_idx]}

        '''=====================================   Coor+Estimation   ================================================'''
        if self.choosing_method in ['Coor+Estimation1', 'Coor+Estimation2', 'Coor+Estimation2+Sim']:
            # set model to last received global model
            self.model.optimizer.set_params(self.model.optimizer.w_on_last_update)
            # update values of data in buffer
            if self.last_participate_round == round - 1:
                for y in self.distributed_labels.keys():
                    buffer2 = queue.PriorityQueue()
                    while self.buffer[y].qsize() != 0:
                        (val, idx) = self.buffer[y].get()  # obtain stored data
                        if self.choosing_method == 'Coor+Estimation2+Sim':
                            grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]],
                                                       layers=2)  # gradient
                        else:
                            grad = self.model.gradient(x=[self.train_data['x'][idx]],
                                                       y=[self.train_data['y'][idx]])  # gradient
                        val = self.compute_projection_value(grad)

                        # 使用缓存
                        self.sample_gradients_cache[idx] = grad
                        self.sample_projections_cache[idx] = val

                        buffer2.put((val, idx))
                    self.buffer[y] = buffer2
            # receive new data
            for i in range(int(round * self.speed), int((round + 1) * self.speed)):
                idx = i % self.num_train_samples
                y = self.train_data['y'][idx]
                if self.choosing_method == 'Coor+Estimation2+Sim':
                    grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]],
                                               layers=2)  # gradient
                else:
                    grad = self.model.gradient(x=[self.train_data['x'][idx]], y=[self.train_data['y'][idx]])  # gradient

                # 缓存梯度信息
                self.sample_gradients_cache[idx] = grad
                self.sample_projections_cache[idx] = self.compute_projection_value(grad)

                # update local gradient estimator
                if self.local_grad_cnt == 0:
                    self.local_grad_sum = [np.array(g.cpu()) for g in grad]
                    self.local_grad_cnt += 1
                else:
                    for i in range(len(grad)):
                        self.local_grad_sum[i] += np.array(grad[i].cpu())
                    self.local_grad_cnt += 1
                # exclude samples without allocated labels
                if y not in self.distributed_labels.keys():
                    # print(y)
                    # exit('Samples without allocated labels!')
                    continue
                val = self.compute_projection_value(grad)
                new_val_idx = (val, idx)
                old_val_idx = self.buffer[y].get()

                # ============ 添加回收机制 ============
                if old_val_idx[0] <= new_val_idx[0]:
                    self.buffer[y].put(new_val_idx)
                    self.buffer_idx.remove(old_val_idx[1])
                    self.buffer_idx.append(new_val_idx[1])

                    # 将旧数据放入回收区
                    self.add_to_recycle_buffer(old_val_idx[1], reason='投影较低被新样本淘汰')
                else:
                    self.buffer[y].put(old_val_idx)
                    # 新数据直接放入回收区
                    self.add_to_recycle_buffer(idx, reason='投影不足未能进入缓冲区')

            # ============ 管理回收区 ============
            self.manage_recycle_buffer(round)

            self.data = {'x': [self.train_data['x'][i] for i in self.buffer_idx],
                         'y': [self.train_data['y'][i] for i in self.buffer_idx]}

        '''=====================================   Coor+FIFO   ================================================'''
        if self.choosing_method in ['Coor+FIFO']:
            # set model to last received global model
            self.model.optimizer.set_params(self.model.optimizer.w_on_last_update)
            # receive new data
            for i in range(int(round * self.speed), int((round + 1) * self.speed)):
                idx = i % self.num_train_samples
                y = self.train_data['y'][idx]
                # exclude samples without allocated labels
                if y not in self.distributed_labels.keys():
                    continue
                val = int(i)
                new_val_idx = (val, idx)
                old_val_idx = self.buffer[y].get()

                # ============ 添加回收机制 ============
                if old_val_idx[0] <= new_val_idx[0]:
                    self.buffer[y].put(new_val_idx)
                    self.buffer_idx.remove(old_val_idx[1])
                    self.buffer_idx.append(new_val_idx[1])

                    # 将旧数据放入回收区
                    self.add_to_recycle_buffer(old_val_idx[1], reason='FIFO淘汰')
                else:
                    self.buffer[y].put(old_val_idx)
                    # 新数据直接放入回收区
                    self.add_to_recycle_buffer(idx, reason='FIFO未能进入缓冲区')

            # ============ 管理回收区 ============
            self.manage_recycle_buffer(round)

            self.data = {'x': [self.train_data['x'][i] for i in self.buffer_idx],
                         'y': [self.train_data['y'][i] for i in self.buffer_idx]}

        return self.buffer_idx

    def train(self, round, num_epochs=1, batch_size=None, minibatch=None, lr=None):
        """Trains on self.model using the client's train_data.

        Args:
            num_epochs: Number of epochs to train.
            batch_size: Size of training batches.
        Return:
            comp: number of FLOPs executed in training process
            num_samples: number of samples used in training
            averaged_loss: loss averaged over each stochastic update of the last epoch
            minibatch: whether to use minibatch
            update: set of weights
        """
        if batch_size is None or batch_size == -1:
            batch_size = self.num_train_samples
        if minibatch is None:
            data = self.data
            comp, update, averaged_loss = self.model.train(data, num_epochs, batch_size, lr)
        else:
            frac = min(1.0, minibatch)
            num_data = max(1, int(frac * len(self.train_data['x'])))
            # TODO: fix smapling from lists
            xs, ys = zip(*self.rng.sample(list(zip(self.train_data['x'], self.train_data['y'])), num_data))
            data = {'x': xs, 'y': ys}
            comp, update, averaged_loss = self.model.train(data, num_epochs, num_data, lr)

        self.last_participate_round = round
        if self.choosing_method in ['Dream', 'Estimation', 'Estimation1', 'Estimation2', 'Estimation3']:
            num_train_samples = len(self.train_data['y'])
        if self.choosing_method in ['Estimation', 'Estimation1', 'Estimation2', 'Estimation3']:
            self.local_grad = [g / self.local_grad_cnt for g in self.local_grad_sum]  # local grad estimator
            self.delta_local_grad = [self.local_grad[i] - self.last_local_grad[i] for i in
                                     range(len(self.local_grad))]  # update of estimator
            self.last_local_grad = self.local_grad
            self.local_grad, self.local_grad_sum, self.local_grad_cnt = 0, 0, 0

        return comp, num_train_samples, averaged_loss, update

    def train_Coor(self, round, num_epochs=1, batch_size=None, minibatch=None, lr=None):
        """Trains on self.model using the client's train_data.

        Args:
            num_epochs: Number of epochs to train.
            batch_size: Size of training batches.
        Return:
            comp: number of FLOPs executed in training process
            num_samples: number of samples used in training
            averaged_loss: loss averaged over each stochastic update of the last epoch
            minibatch: whether to use minibatch
            update: set of weights
        """
        if batch_size is None or batch_size == -1:
            batch_size = self.num_train_samples
        if minibatch is None:
            data = self.data
            comp, update, averaged_loss = self.model.train_Coor(data, num_epochs, batch_size, lr,
                                                                self.distributed_labels)

        self.last_participate_round = round
        if self.choosing_method in ['Coor+Estimation1', 'Coor+Estimation2', 'Coor+Estimation2+Sim']:
            self.local_grad = [g / self.local_grad_cnt for g in self.local_grad_sum]
            self.delta_local_grad = [self.local_grad[i] - self.last_local_grad[i] for i in range(len(self.local_grad))]
            self.last_local_grad = self.local_grad
            self.local_grad, self.local_grad_sum, self.local_grad_cnt = 0, 0, 0

        if self.choosing_method in ['Coor+Dream', 'Coor+Estimation1', 'Coor+Estimation2', 'Coor+Estimation2+Sim',
                                    'Coor+FIFO']:
            num_train_samples = self.new_num_train_samples
        return comp, num_train_samples, averaged_loss, update

    def reinit_model(self):
        self._model.optimizer.initialize_w()

    def test(self, model):
        """Test given model on self.eval_data.
        Args:
            model: model to measure metrics on
        Return:
            dict of metrics returned by the model.
        """
        return model.test(self.eval_data)

    @property
    def num_train_samples(self):
        return len(self.train_data['y'])

    @property
    def num_test_samples(self):
        return len(self.eval_data['y'])

    @property
    def num_data_samples(self):
        return len(self.data['y'])

    @property
    def num_recycle_samples(self):
        return len(self.recycle_buffer)

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model):
        warnings.warn('The current implementation shares the model among all clients.'
                      'Setting it on one client will effectively modify all clients.')
        self._model = model