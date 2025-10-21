from torchvision import datasets, transforms
import torch
from lenet import LeNet
import torch.nn as nn

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

print(len(train_dataset))
print(len(test_dataset))

print(train_dataset[0][0].shape)

LEARNING_RATE = 0.001
EPOCHS = 5

def train(model, epoch, train_loader, criterion, optimizer):
    model.train()
    for batch_idx, (images, labels) in enumerate(train_loader):
        # 将数据移动到指定的设备 (CPU 或 GPU)
        images, labels = images.to(device), labels.to(device)
        
        # 1. 前向传播：计算预测输出
        outputs = model(images)
        
        # 2. 计算损失
        loss = criterion(outputs, labels)
        
        # 3. 反向传播与优化
        optimizer.zero_grad() # 清空过往梯度
        loss.backward()       # 计算当前梯度
        optimizer.step()      # 更新模型参数
        
        # 打印训练信息
        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

def test(model, epoch, test_loader, criterion):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f'Epoch [{epoch+1}/{EPOCHS}], Test Accuracy: {accuracy:.2f}%')



if __name__ == '__main__':
    model = LeNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.to(device)
    print(model)

    # 创建保存模型的目录，按照时间创建指定时间戳的子目录
    import time
    timestamp = time.strftime('%Y%m%d%H%M%S', time.localtime())
    save_path = f'models/{timestamp}'

    import os
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    os.makedirs(save_path + "/best_model", exist_ok=True)
    os.makedirs(save_path + "/last_model", exist_ok=True)
    os.makedirs(save_path + "/checkpoints", exist_ok=True)


    for epoch in range(EPOCHS):
        train(model, epoch, train_loader, criterion, optimizer)
        test(model, epoch, test_loader, criterion)
        torch.save(model.state_dict(), f'{save_path}/checkpoints/lenet_epoch_{epoch+1}.pth')
    # 保存最后的模型
    torch.save(model.state_dict(), f'{save_path}/last_model/lenet_last.pth')
    print(f'Models are saved in {save_path}')