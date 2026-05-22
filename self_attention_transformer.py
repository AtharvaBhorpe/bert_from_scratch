# /// script
# dependencies = ["matplotlib", "numpy", "torch"]
# ///

import marimo

__generated_with = "0.23.6"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    # Setup
    import sys
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import matplotlib.pyplot as plt
    import math
    import random

    # Check GPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print("No GPU detected. Some cells may run slowly.")
        print("Go to Runtime -> Change runtime type -> GPU")

    print(f"\nPython {sys.version.split()[0]}")
    print(f"\nPytorch {torch.__version__}")

    # Set random seeds for reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f"Random seed set to {SEED}")

    # '%matplotlib inline' command supported automatically in marimo
    return F, math, nn, plt, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Scaled Dot-Product Attention
    """)
    return


@app.cell
def _(F, math, torch):
    def scaled_dot_product_attention(Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.

        Args:
            Q: Query tensor (batch, num_heads, seq_length, d_k)
            K: Key tensor (batch, num_heads, seq_length, d_k)
            V: Value tensor (batch, num_heads, seq_length, d_k)
            mask: Optional mask tensor

        Returns:
            output: Weighted values (batch, num_heads, seq_length, d_v)
            attention_weights: Softmax attention weights (batch, num_heads, seq_length, seq_length)
        """
        d_k = Q.size(-1)

        # 1. Compute attention scores: dot-product of Query and Key
        scores = torch.matmul(Q, K.transpose(-2, -1))  # (batch, heads, seq_length, seq_length)

        # 2. Scale the attention scores by sqrt(d_k)
        scores = scores / math.sqrt(d_k)

        # 3. Apply mask (if provided)
        if mask is not None:
            scores = scores.mask_fill(mask == 0, float('-inf'))

        # 4. Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)  # dim=-1 -> softmax to be applied on the last dimension of scores, i.e., seq_length

        # 5. Multiply by values
        output = torch.matmul(attention_weights, V)  # (batch, heads, seq, d_v)

        return output, attention_weights

    return (scaled_dot_product_attention,)


@app.cell
def _(scaled_dot_product_attention, torch):
    # Verify the algorith with an example
    Q = torch.tensor([[[1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 1.0]]]).unsqueeze(1)  # (1, 1, 3, 2)

    K = torch.tensor([[[1.0, 1.0],
                        [0.0, 1.0],
                        [1.0, 0.0]]]).unsqueeze(1)

    V = torch.tensor([[[1.0, 2.0],
                        [3.0, 4.0],
                        [5.0, 6.0]]]).unsqueeze(1)

    output, weights = scaled_dot_product_attention(Q, K, V)

    print("Attention weights (row = query word, col = key word):")
    print(weights[0, 0].detach().numpy().round(2))
    print(f"\nOutput for first word: {output[0, 0, 0].detach().numpy().round(2)}")
    print(f"Expected (from article): ~[3.0, 4.0]")
    return (weights,)


@app.cell
def _(plt, weights):
    # 📊 Visualize the attention weights
    plt.figure(figsize=(6, 5))
    plt.imshow(weights[0, 0].detach().numpy(), cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(label='Attention Weight')
    plt.xticks([0, 1, 2], ['Word 1', 'Word 2', 'Word 3'])
    plt.yticks([0, 1, 2], ['Word 1', 'Word 2', 'Word 3'])
    plt.xlabel("Key (attending TO)")
    plt.ylabel("Query (attending FROM)")
    plt.title("Attention Weights Matrix")

    # Add text annotations
    for i in range(3):
        for j in range(3):
            val = weights[0, 0, i, j].item()
            plt.text(j, i, f"{val:.2f}", ha='center', va='center',
                     color='white' if val > 0.5 else 'black', fontsize=12)

    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Multi-Head Attention
    """)
    return


@app.cell
def _(nn, scaled_dot_product_attention):
    class MultiHeadAttention(nn.Module):
        """
        Multi-Head Attention mechanism.

        Instead of one attention function, we run h parallel attention "heads",
        each with its own learned Q, K, V projections.
        """
        def __init__(self, d_model, num_heads):
            super().__init__()
            assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

            self.d_model = d_model
            self.num_heads = num_heads
            self.d_k = d_model // num_heads  # Dimension per head

            # Learned projection matrices
            self.W_Q = nn.Linear(d_model, d_model)
            self.W_K = nn.Linear(d_model, d_model)
            self.W_V = nn.Linear(d_model, d_model)
            self.W_O = nn.Linear(d_model, d_model)  # Output projection

        def forward(self, x, mask=None):
            batch_size, seq_length, _ = x.shape

            # Project to Q, K, V
            Q = self.W_Q(x)  # (batch, seq, d_models)
            K = self.W_K(x)
            V = self.W_V(x)

            # Reshape to (batch, num_heads, seq_len, d_k)
            Q = Q.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
            K = K.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
            V = V.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)

            # Apply scaled dot-product attention
            attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

            # Concatenate heads: (batch, seq_len, d_model)
            attn_output = attn_output.transpose(1, 2).contiguous().view(
                batch_size, seq_length, self.d_model
            )

            # Final linear projection
            output = self.W_O(attn_output)

            return output, attn_weights

    return (MultiHeadAttention,)


@app.cell
def _(MultiHeadAttention, torch):
    # Test multi-head attention
    d_model = 64
    num_heads = 4
    mha = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(1, 5, d_model)
    # Random input: batch=1, seq_len=5, d_model=64
    output_1, attn_weights = mha(x)
    print(f'Input shape:           {x.shape}')
    print(f'Output shape:          {output_1.shape}')
    print(f'Attention weights:     {attn_weights.shape}')
    print(f'  (batch, heads, seq, seq)')
    return attn_weights, num_heads


@app.cell
def _(attn_weights, num_heads, plt):
    # 📊 Visualize attention patterns across all heads
    fig, axes = plt.subplots(1, num_heads, figsize=(16, 4))
    words = ['Word₁', 'Word₂', 'Word₃', 'Word₄', 'Word₅']

    for head_idx in range(num_heads):
        ax = axes[head_idx]
        weights_np = attn_weights[0, head_idx].detach().numpy()
        im = ax.imshow(weights_np, cmap='Blues', vmin=0, vmax=weights_np.max())
        ax.set_title(f"Head {head_idx + 1}", fontsize=12, fontweight='bold')
        ax.set_xticks(range(5))
        ax.set_xticklabels(words, rotation=45, fontsize=8)
        ax.set_yticks(range(5))
        ax.set_yticklabels(words, fontsize=8)

    plt.suptitle("Multi-Head Attention — Each Head Learns Different Patterns", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    print("💡 Notice how each head has a DIFFERENT attention pattern!")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Feed-Forward Network

    The Transformer encoder block also contains a position-wise feed-forward network: two linear layers with a ReLU activation in between.

    $$\text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2$$

    Computationally: this acts as a "thinking" step. After attention gathers relevant information from other words, the FFN processes that information independently at each position.
    """)
    return


@app.cell
def _(nn):
    class FeedForward(nn.Module):
        """
        Position-wise Feed-Forward Network.

        Two linear transformations with ReLU in between.
        The inner dimension is typically 4x the model dimension.
        """
        def __init__(self, d_model, d_ff):
            super().__init__()
            self.linear1 = nn.Linear(d_model, d_ff)
            self.linear2 = nn.Linear(d_ff, d_model)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.linear2(self.relu(self.linear1(x)))

    return (FeedForward,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Layer Normalization
    """)
    return


@app.cell
def _(nn, torch):
    class LayerNorm(nn.Module):
        """
        Layer Normalization (Ba et al., 2016).

        Normalizes the last dimension of the input to have
        zero mean and unit variance, then applies learned
        scale (gamma) and shift (beta).
        """
        def __init__(self, d_model, eps=1e-6):
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(d_model))
            self.beta = nn.Parameter(torch.zeros(d_model))
            self.eps = eps

        def forward(self, x):
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True)
            return self.gamma * (x - mean) / (std + self.eps) + self.beta

    return (LayerNorm,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Transformer Encoder Block
    """)
    return


@app.cell
def _(FeedForward, LayerNorm, MultiHeadAttention, nn):
    class TransformerEncoderBlock(nn.Module):
        """
        One Transformer encoder block:
          1. Multi-Head Self-Attention + Residual + LayerNorm
          2. Feed-Forward Network + Residual + LayerNorm
        """
        def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
            super().__init__()
            self.attention = MultiHeadAttention(d_model, num_heads)
            self.feed_forward = FeedForward(d_model, d_ff)
            self.norm1 = LayerNorm(d_model)
            self.norm2 = LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, mask=None):
            # Self-attention with residual connection and layer norm
            attn_output, attn_weights = self.attention(x, mask)
            x = self.norm1(x + self.dropout(attn_output))

            # Feed-forward with residual connection and layer norm
            ff_output = self.feed_forward(x)
            x = self.norm2(x + self.dropout(ff_output))

            return x, attn_weights

    return (TransformerEncoderBlock,)


@app.cell
def _(TransformerEncoderBlock, torch):
    # Test the full encoder block
    encoder_block = TransformerEncoderBlock(d_model=64, num_heads=4, d_ff=256)
    x_1 = torch.randn(1, 5, 64)
    output_2, weights_1 = encoder_block(x_1)
    print(f'Input shape:  {x_1.shape}')
    print(f'Output shape: {output_2.shape}')
    print('✅ Same shape in and out — this is key for stacking blocks!')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Stack Multiple Encoder Blocks

    BERT-Base uses 12 encoder blocks stacked on top of each other. Implement the `TransformerEncoder` class that stacks N blocks.
    """)
    return


@app.cell
def _(TransformerEncoderBlock, nn):
    class TransformerEncoder(nn.Module):
        """
        Stack of N Transformer encoder blocks.

        Args:
            num_layers: Number of encoder blocks to stack
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward inner dimension
            dropout: Dropout rate
        """
        def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
            super().__init__()

            # ==============================
            # Create a nn.ModuleList containing num_layers
            # TransformerEncoderBlock instances
            # ==============================
            self.layers = nn.ModuleList([
                TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
                ])

        def forward(self, x, mask=None):
            """
            Pass input through all encoder blocks sequentially.
            Return the final output and attention weights from the LAST layer.
            """
            attn_weights = None

            # ==============================
            # Loop through self.layers and pass x through each
            # ==============================
            for layer in self.layers:  
                x, attn_weights = layer(x, mask)  

            return x, attn_weights

    return (TransformerEncoder,)


@app.cell
def _(TransformerEncoder, torch):
    # ✅ Verification
    encoder = TransformerEncoder(num_layers=6, d_model=64, num_heads=4, d_ff=256)
    test_input = torch.randn(2, 10, 64)  # batch=2, seq_len=10
    test_output, test_weights = encoder(test_input)

    assert test_output.shape == (2, 10, 64), f"❌ Expected shape (2, 10, 64), got {test_output.shape}"
    assert test_weights.shape == (2, 4, 10, 10), f"❌ Expected attention shape (2, 4, 10, 10), got {test_weights.shape}"
    print(f"✅ TransformerEncoder works! Output shape: {test_output.shape}")
    print(f"   6 layers stacked, each with 4 attention heads")
    print(f"   Total parameters: {sum(p.numel() for p in encoder.parameters()):,}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Implement Positional Encoding

    The Transformer has no built-in notion of word order. We need to inject positional information. Implement sinusoidal positional encoding:

    $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
    $$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

    Computationally: even dimensions use sine, odd dimensions use cosine, with frequencies that decrease as the dimension increases. This creates a unique "fingerprint" for each position.
    """)
    return


@app.cell
def _(math, nn, torch):
    class PositionalEncoding(nn.Module):
        """
        Sinusoidal positional encoding.

        Adds a fixed positional signal to the input embeddings
        so the model knows the order of words.
        """
        def __init__(self, d_model, max_len=512):
            super().__init__()

            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

            # ==============================
            # Step 1: Compute the division term: 10000^(2i/d_model)
            #         Hint: use torch.exp and torch.arange
            # Step 2: Apply sin to even indices (0, 2, 4, ...)
            # Step 3: Apply cos to odd indices (1, 3, 5, ...)
            # ==============================

            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)  # (even indices)
            pe[:, 1::2] = torch.cos(position * div_term)  # (odd indices)

            # Register as buffer (not a parameter — it's fixed)
            self.register_buffer('pe', pe.unsqueeze(0))

        def forward(self, x):
            """Add positional encoding to input embeddings."""
            return x + self.pe[:, :x.size(1)]

    return (PositionalEncoding,)


@app.cell
def _(PositionalEncoding, torch):
    # ✅ Verification
    pos_enc = PositionalEncoding(d_model=64, max_len=100)
    test_x = torch.zeros(1, 50, 64)
    encoded = pos_enc(test_x)

    assert encoded.shape == (1, 50, 64), f"❌ Expected shape (1, 50, 64), got {encoded.shape}"
    assert not torch.allclose(encoded[0, 0], encoded[0, 1]), "❌ Different positions should have different encodings"
    print("✅ Positional encoding works!")
    return (pos_enc,)


@app.cell
def _(plt, pos_enc):
    # 📊 Visualize the positional encoding
    pe = pos_enc.pe[0, :50, :64].numpy()

    plt.figure(figsize=(12, 5))
    plt.imshow(pe.T, cmap='RdBu', aspect='auto', interpolation='nearest')
    plt.colorbar(label='Encoding Value')
    plt.xlabel("Position in Sequence")
    plt.ylabel("Embedding Dimension")
    plt.title("Sinusoidal Positional Encoding\n(each position has a unique pattern)")
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Putting It All Together: Attention on Real Text

    Let us run our Transformer encoder on a real sentence and visualize what the attention heads learn.
    """)
    return


@app.cell
def _(PositionalEncoding, TransformerEncoder, nn, torch):
    # Simple tokenizer for our demo
    sentence = 'the cat sat on it'
    words_1 = sentence.split()
    word_to_idx = {w: i for i, w in enumerate(set(words_1))}
    idx_to_word = {i: w for w, i in word_to_idx.items()}

    # Build a simple model
    class SimpleTransformerDemo(nn.Module):

        def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model)
            self.pos_encoding = PositionalEncoding(d_model)
            self.encoder = TransformerEncoder(num_layers, d_model, num_heads, d_ff)

        def forward(self, input_ids):
            x = self.embedding(input_ids)
            x = self.pos_encoding(x)
            output, attn_weights = self.encoder(x)
            return (output, attn_weights)
    vocab_size = len(word_to_idx)
    demo_model = SimpleTransformerDemo(vocab_size=vocab_size, d_model=32, num_heads=4, d_ff=128, num_layers=2)
    input_ids = torch.tensor([[word_to_idx[w] for w in words_1]])
    with torch.no_grad():
        output_3, attn_weights_1 = demo_model(input_ids)
    # Encode the sentence
    print(f"Sentence: '{sentence}'")
    print(f'Input shape:            {input_ids.shape}')
    print(f'Contextual output:      {output_3.shape}')
    print(f'Attention weights:      {attn_weights_1.shape}')
    return attn_weights_1, sentence, words_1


@app.cell
def _(attn_weights_1, plt, sentence, words_1):
    # 📊 Attention heatmap — which words attend to which?
    fig_1, axes_1 = plt.subplots(1, 4, figsize=(18, 4))
    for head_idx_1 in range(4):
        ax_1 = axes_1[head_idx_1]
        weights_np_1 = attn_weights_1[0, head_idx_1].detach().numpy()
        im_1 = ax_1.imshow(weights_np_1, cmap='Purples', vmin=0)
        ax_1.set_title(f'Head {head_idx_1 + 1}', fontsize=13, fontweight='bold')
        ax_1.set_xticks(range(len(words_1)))
        ax_1.set_xticklabels(words_1, rotation=45, fontsize=11)
        ax_1.set_yticks(range(len(words_1)))
        ax_1.set_yticklabels(words_1, fontsize=11)
        for i_1 in range(len(words_1)):
            for j_1 in range(len(words_1)):
                val_1 = weights_np_1[i_1, j_1]  # Annotate values
                ax_1.text(j_1, i_1, f'{val_1:.2f}', ha='center', va='center', fontsize=8, color='white' if val_1 > 0.4 else 'black')
    plt.suptitle(f'Self-Attention Heatmaps: "{sentence}"', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.show()
    print('💡 Each head develops a DIFFERENT attention pattern.')
    print("   In a trained model, 'it' would strongly attend to 'cat' (coreference).")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
