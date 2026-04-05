import numpy as np 

#def save_to_file(filename, name, data):
#    with open(filename, "w") as f:
#        f.write(f"{name}\n")
#        f.write(f"Shape: {data.shape}\n\n")
#
#        # Handle 3D tensors (batch/head level)
#        if len(data.shape) == 3:
#            for i in range(data.shape[0]):
#                f.write(f"{name}[{i}]:\n")
#           #     f.write(np.array2string(data[i], separator=', '))
#                f.write(np.array2string(data, separator=', ', max_line_width=100000))
#                f.write("\n\n")
#
#        # Handle 2D tensors
#        elif len(data.shape) == 2:
#            f.write(np.array2string(data, separator=', '))
#            f.write("\n")
#
#        # Handle others
#        else:
#            f.write(str(data))
#
def save_to_file(filename, name, data):
    with open(filename, "w") as f:
        f.write(f"{name} = {{\n")

        # Handle 2D tensors
        if len(data.shape) == 2:
            for i in range(data.shape[0]):
                row_str = ", ".join(f"{x:.2f}" for x in data[i])

                # add comma except last row
                if i < data.shape[0] - 1:
                    f.write(f"  {{{row_str}}},\n")
                else:
                    f.write(f"  {{{row_str}}}\n")

        # Handle 3D tensors (multiple matrices)
        elif len(data.shape) == 3:
            for b in range(data.shape[0]):
                f.write(f"// {name}[{b}]\n")
                f.write("{\n")
                for i in range(data.shape[1]):
                    row_str = ", ".join(f"{x:.2f}" for x in data[b][i])

                    if i < data.shape[1] - 1:
                        f.write(f"  {{{row_str}}},\n")
                    else:
                        f.write(f"  {{{row_str}}}\n")
                f.write("},\n")

        # Handle 1D
        else:
            row_str = ", ".join(f"{x:.2f}" for x in data)
            f.write(f"  {{{row_str}}}\n")

        f.write("};\n")


class MultiHeadAttention:
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias=False):
        self.num_heads = num_heads
        self.num_hiddens = num_hiddens
        self.d_k = self.d_v = num_hiddens // num_heads
        
       #  self.W_q = np.random.randint(0, 4, (num_hiddens, num_hiddens))
       #  self.W_k = np.random.randint(0, 4, (num_hiddens, num_hiddens))
       #  self.W_v = np.random.randint(0, 4, (num_hiddens, num_hiddens))
       #  self.W_o = np.random.randint(0, 4, (num_hiddens, num_hiddens))
        self.W_q = np.round(np.random.uniform(0, 0.1, (num_hiddens, num_hiddens)), 2)
        self.W_k = np.round(np.random.uniform(0, 0.1, (num_hiddens, num_hiddens)), 2)
        self.W_v = np.round(np.random.uniform(0, 0.1, (num_hiddens, num_hiddens)), 2)
        self.W_o = np.round(np.random.uniform(0, 0.1, (num_hiddens, num_hiddens)), 2)

#        self.W_q = np.round(np.random.uniform(0, 1, (num_hiddens, num_hiddens)), 2)
#        self.W_k = np.round(np.random.uniform(0, 1, (num_hiddens, num_hiddens)), 2)
#        self.W_v = np.round(np.random.uniform(0, 1, (num_hiddens, num_hiddens)), 2)
#        self.W_o = np.round(np.random.uniform(0, 1, (num_hiddens, num_hiddens)), 2)


        
        if bias:
            self.b_q = np.random.rand(num_hiddens)
            self.b_k = np.random.rand(num_hiddens)
            self.b_v = np.random.rand(num_hiddens)
            self.b_o = np.random.rand(num_hiddens)
        else:
            self.b_q = self.b_k = self.b_v = self.b_o = np.zeros(num_hiddens)

    def transpose_qkv(self, X):
        X = X.reshape(X.shape[0], X.shape[1], self.num_heads, -1)
        X = X.transpose(0, 2, 1, 3)
        return X.reshape(-1, X.shape[2], X.shape[3])
    
    def transpose_output(self, X):
        X = X.reshape(-1, self.num_heads, X.shape[1], X.shape[2])
        X = X.transpose(0, 2, 1, 3)
        return X.reshape(X.shape[0], X.shape[1], -1)
    
    def scaled_dot_product_attention(self, Q, K, V, valid_lens):
        d_k = Q.shape[-1]

        # Q x K^T
        scores_raw = np.matmul(Q, K.transpose(0, 2, 1))
        print("\nQ x K^T (before scaling):\n", scores_raw)

        scores = scores_raw / np.sqrt(d_k)
        
        if valid_lens is not None:
            mask = np.arange(scores.shape[-1]) < valid_lens[:, None]
            scores = np.where(mask[:, None, :], scores, -np.inf)

        # Softmax
        attention_weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attention_weights /= attention_weights.sum(axis=-1, keepdims=True)

        print("\nSoftmax(QK^T):\n", attention_weights)

        return np.matmul(attention_weights, V)
    
    def forward(self, queries, keys, values, valid_lens):
        # Save input
        save_to_file("./data/X.txt", "Input X", queries)
        save_to_file("./data/Y.txt", "Input X", keys)

        # Save weights
        save_to_file("./data/W_q.txt", "W_q", self.W_q)
        save_to_file("./data/W_k.txt", "W_k", self.W_k)
        save_to_file("./data/W_v.txt", "W_v", self.W_v)

        # Linear projections
        Q_linear = np.dot(queries, self.W_q) + self.b_q
        K_linear = np.dot(keys, self.W_k) + self.b_k
        V_linear = np.dot(values, self.W_v) + self.b_v

        save_to_file("./data/Q_before.txt", "Q before split", Q_linear)
        save_to_file("./data/K_before.txt", "K before split", K_linear)
        save_to_file("./data/V_before.txt", "V before split", V_linear)
        save_to_file("./data/b_q.txt", "b_q", self.b_q)

        # Split heads
        Q_heads = self.transpose_qkv(Q_linear)
        K_heads = self.transpose_qkv(K_linear)
        V_heads = self.transpose_qkv(V_linear)

        save_to_file("./data/Q_after_heads.txt", "Q after split heads", Q_heads)
        save_to_file("./data/K_after_heads.txt", "K after split heads", K_heads)
        save_to_file("./data/V_after_heads.txt", "V after split heads", V_heads)

        if valid_lens is not None:
            valid_lens = np.repeat(valid_lens, self.num_heads, axis=0)

        d_k = Q_heads.shape[-1]

        # QK^T
        scores = np.matmul(Q_heads, K_heads.transpose(0, 2, 1))
        save_to_file("./data/QK_all_heads.txt", "QK^T (all heads)", scores)

        # Scale
        scores = scores / np.sqrt(d_k)
        save_to_file("./data/QK_scaled.txt", "QK^T / sqrt(d_k)", scores)

        if valid_lens is not None:
            mask = np.arange(scores.shape[-1]) < valid_lens[:, None]
            scores = np.where(mask[:, None, :], scores, -np.inf)

        # Softmax
        attention_weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        print("\nSum of exp(x):\n", attention_weights.sum(axis=-1))
        attention_weights /= attention_weights.sum(axis=-1, keepdims=True)

        save_to_file("./data/Softmax_all_heads.txt", "Softmax(QK^T)", attention_weights)

        # Optional: separate per head (clean view)
        for i in range(attention_weights.shape[0]):
            save_to_file(f"./data/head_{i}_detail.txt", f"Head {i} Softmax", attention_weights[i])

        output = np.matmul(attention_weights, V_heads)
        save_to_file("./data/Output_each_head.txt", "Output_heads", output)

        output_concat = self.transpose_output(output)
        save_to_file("./data/Output_concat.txt", "Output_concat", output_concat)
        return np.dot(output_concat, self.W_o) + self.b_o


# ===== MAIN =====
num_hiddens, num_heads = 20, 5
attention = MultiHeadAttention(num_hiddens, num_heads, dropout=0.5, bias=False)

batch_size, num_queries, num_kvpairs = 2, 4, 6
#  valid_lens = np.array([3, 2])
valid_lens = None

# Use integer values (0 → 3) for easier debugging
# X = np.random.randint(0, 4, (batch_size, num_queries, num_hiddens))
# Y = np.random.randint(0, 4, (batch_size, num_kvpairs, num_hiddens))
# X = np.round(np.random.uniform(0, 1, (num_hiddens, num_hiddens)), 2)
# Y = np.round(np.random.uniform(0, 1, (num_hiddens, num_hiddens)), 2)
X = np.random.randint(0, 101, (batch_size, num_queries, num_hiddens)) / 100
Y = np.random.randint(0, 101, (batch_size, num_kvpairs, num_hiddens)) / 100



# Forward pass
output = attention.forward(X, Y, Y, valid_lens)

print("\nOutput shape:", output.shape)
print("\nOutput data:\n", output)


