import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)
    
class Encoder(nn.Module):
    def __init__(self, in_channels, base_channels):
        super().__init__()

        self.block1 = ConvBlock(in_channels, base_channels)
        self.block2 = ConvBlock(base_channels, base_channels * 2)
        self.block3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.block4 = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        s1 = self.block1(x)
        s2 = self.block2(self.pool(s1))
        s3 = self.block3(self.pool(s2))
        s4 = self.block4(self.pool(s3))
        
        return s1, s2, s3, s4
    
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.block = ConvBlock(in_channels, out_channels)  # 256 → 512

    def forward(self, x):
        return self.block(self.pool(x)) # (B, 512, 8, 8, 8)
    
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        #Upsample by 2x and reduce channels by half
        self.upsample = nn.ConvTranspose3d(
            in_channels, out_channels,
            kernel_size=2, stride=2   
            )
        #ConvBlock to refine features after concatenation
        self.conv_block = ConvBlock(in_channels, out_channels)  # 512 → 256

    def forward(self, x, skip):
        x = self.upsample(x)  # Upsample the input

        if x.shape != skip.shape:
            # If shapes don't match, we need to crop the skip connection
            diff_depth = skip.size(2) - x.size(2)
            diff_height = skip.size(3) - x.size(3)
            diff_width = skip.size(4) - x.size(4)

            skip = skip[:, :, 
                        diff_depth // 2 : skip.size(2) - (diff_depth - diff_depth // 2),
                        diff_height // 2 : skip.size(3) - (diff_height - diff_height // 2),
                        diff_width // 2 : skip.size(4) - (diff_width - diff_width // 2)
                        ]
        x = torch.cat((x, skip), dim=1)  # Concatenate with skip connection
        return self.conv_block(x)  # Refine features after concatenation
    
class UNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, base_channels=32):
        super().__init__()

        b = base_channels
        self.encoder = Encoder(in_channels, b)
        self.bottleneck = Bottleneck(b * 8, b * 16)

        #Decoder mirrors the encoder but in reverse order
        self.decoder4 = DecoderBlock(b * 16, b * 8) # 512 → 256
        self.decoder3 = DecoderBlock(b * 8, b * 4)  # 256 → 128
        self.decoder2 = DecoderBlock(b * 4, b * 2)  # 128 → 64
        self.decoder1 = DecoderBlock(b * 2, b)      # 64 → 32

        self.output_head = nn.Conv3d(b, out_channels, kernel_size=1)  # Final 1x1 convolution to get desired output channels

    def forward(self, x):
        s1, s2, s3, s4 = self.encoder(x) # Enconder outputs for skip connections
        b = self.bottleneck(s4) # Bottleneck output 
        
        # Decoder with skip connections
        x = self.decoder4(b, s4) # Decoder block 4 with skip connection from encoder block 4
        x = self.decoder3(x, s3) # Decoder block 3 with skip connection from encoder block 3
        x = self.decoder2(x, s2) # Decoder block 2 with skip connection from encoder block 2
        x = self.decoder1(x, s1) # Decoder block 1 with skip connection from encoder block 1

        return self.output_head(x) # Final output after 1x1 convolution
