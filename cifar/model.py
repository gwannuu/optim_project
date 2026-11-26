import flax.linen as nn


class CNN(nn.Module):
    """Small VGG-style network: three stages of two 3x3 convolutions, then global pooling and a linear layer."""

    width: int = 64
    num_classes: int = 10

    @nn.compact
    def __call__(self, x):
        for multiplier in (1, 2, 4):
            for _ in range(2):
                x = nn.Conv(self.width * multiplier, (3, 3))(x)
                x = nn.GroupNorm(num_groups=8)(x)
                x = nn.gelu(x)
            x = nn.avg_pool(x, (2, 2), strides=(2, 2))
        x = x.mean(axis=(1, 2))
        return nn.Dense(self.num_classes)(x)
