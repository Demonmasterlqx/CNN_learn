from torchvision import datasets, transforms
import torch
from lenet import LeNet
import torch.nn as nn
from torchvision.utils import save_image

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 展示一些训练数据
train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# 显示出来照片
for images, labels in train_loader:
    print(images.shape)
    print(labels.shape)
    # images 的形状为 [batch, channel, height, width]
    # 保存第一张图片为 sample.png（反归一化/处理不做，因为使用 ToTensor()）
    img = images[0]
    save_image(img, 'sample.png')
    print('Saved sample.png with label', labels[0].item())
    break

model = LeNet()

model.load_state_dict(torch.load('./models/20251021154759/last_model/lenet_last.pth'))
model.to(device)
model.eval()

for images, labels in train_loader:
    images = images.to(device)
    outputs = model(images)
    _, predicted = torch.max(outputs.data, 1)
    print('Predicted labels:', predicted.cpu().numpy())
    # 展示每张图片 以及其预测结果，使用opncv
    import cv2
    import numpy as np
    for i in range(images.size(0)):
        img = images[i].cpu().numpy().squeeze() * 255  # 反归一化
        img = img.astype(np.uint8)
        img = cv2.resize(img, (280, 280), interpolation=cv2.INTER_NEAREST)  # 放大显示
        cv2.imshow(f'Predicted: {predicted[i].item()}', img)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
    