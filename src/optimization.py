import tensorflow as tf

# Chuẩn hóa danh sách weight tensorflow variables thành giá trị thông thường
# Trong Keras 3, model.trainable_weights đôi khi trả về wrapper. 
# tf.GradientTape() thích làm việc với tf.Variable. Hàm này “bóc” .value nếu có, để gradient tính ổn định.
def _unwrap_tf_variables(weights):
    return [w.value() if hasattr(w, 'value') else w for w in weights]

# hỗ trợ tính gradient và loss cho mô hình GATE
class Grads:
    def __init__(self):
        self.mse = tf.keras.losses.MeanSquaredError() # loss MSE để đo sai lệch khi reconstruct feature
        self.wce = tf.nn.weighted_cross_entropy_with_logits # weighted cross entropy loss để đo sai lệch khi reconstruct structure
        self.labels = None # nhãn cấu trúc 
        self.pos_weight = None # trọng số cho class dương trong cấu trúc 
        self.norm = None # hệ số chuẩn hóa 

    def set_labels(self, labels):
        self.labels = labels

    def set_pos_weight(self, pos_weight):
        self.pos_weight = pos_weight

    def set_norm(self, norm):
        self.norm = norm

    # Nếu input là list các tensor feature (multi-feature)
    def grad_multi(self, model, input_data, num_features):
        with tf.GradientTape() as tape:
            tape.watch(model.trainable_weights)
            logits_st = model.get_reconstructed(input_data) # logits dự đoán cho adjacency 
            loss_value_st = self.get_structure_loss(logits_st) # dùng wce để so logits_st với self.labels
            # add feature loss batch
            logits_ft = model(input_data, training=True)
            loss_ft = tf.zeros(1)
            for j in range(num_features):
                loss_ft = tf.add(loss_ft, self.mse(input_data[j], logits_ft[j]))
            loss = tf.add(loss_ft, loss_value_st)
        grads = tape.gradient(loss, model.trainable_weights)
        return loss_ft, loss, grads
    
    # Dùng khi input là 1 tensor feature (N x F)
    def grad_single(self, model, input_data):
        with tf.GradientTape() as tape:
            tape.watch(model.trainable_weights)
            logits_st = model.get_reconstructed(input_data)
            loss_value_st = self.get_structure_loss(logits_st)
            # add feature loss batch
            logits_ft = model(input_data, training=True)
            loss_ft = self.mse(input_data, logits_ft) # so với input_data bằng MSE
            loss = tf.add(loss_ft, loss_value_st)
        grads = tape.gradient(loss, model.trainable_weights)
        return loss_ft, loss, grads
    
    # Dùng khi chỉ tính loss cấu trúc
    def grad_structure(self, model, input_data):
        with tf.GradientTape() as tape:
            tape.watch(model.trainable_weights)
            logits_st = model.get_reconstructed(input_data)
            loss_value_st = self.get_structure_loss(logits_st)
            loss = loss_value_st
        grads = tape.gradient(loss, model.trainable_weights)
        return 0, loss, grads
    
    # Tính loss cấu trúc dùng wce 
    def get_structure_loss(self, logits_st):
        loss_value_st = tf.reduce_sum(self.wce(self.labels, logits_st, pos_weight=self.pos_weight))
        loss_value_st = loss_value_st / (self.labels.shape[0] ** 2) * self.norm
        return loss_value_st
    
    # wrapper cho loss feature
    def get_feature_loss(self, input_data, logits_ft):
        return self.mse(input_data, logits_ft)
