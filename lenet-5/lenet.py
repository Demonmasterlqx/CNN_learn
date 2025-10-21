import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        # 输入图象是 32*32
        self.conv_pool_stack = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=0),
            # 32*32*1 -> 28*28*6
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            # 28*28*6 -> 14*14*6
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0),
            # 14*14*6 -> 10*10*16
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2)
            # 10*10*16 -> 5*5*16
        )
        self.fully_connected_stack = nn.Sequential(
            nn.Linear(in_features=16*5*5, out_features=120),
            nn.Tanh(),

            nn.Linear(in_features=120, out_features=84),
            nn.Tanh(),

            nn.Linear(in_features=84, out_features=10)
        )
    def forward(self, x):
        x = self.conv_pool_stack(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fully_connected_stack(x)
        return x

if __name__ == '__main__':

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = LeNet()
    model.to(device)
    print(model)