import torch
import torch.utils.data as Data
from cv2.typing import map_int_and_double
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import LeNet


def test_data_process():
    test_data = FashionMNIST(root='./data',
                              train=False,
                              transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),
                              # 神经网络
                              download=True)



    test_dataloader = Data.DataLoader(test_data,
                                       batch_size=1,
                                       shuffle=True,
                                       num_workers=0)


    return test_dataloader



def test_model_process(model,test_dataloader):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    #初始化参数
    test_correct=0.0
    test_num=0
    #模型推理的过程中，只进行前向传播，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            test_data_x=test_data_x.to(device)
            test_data_y=test_data_y.to(device)
            #评估模式
            model.eval()
            #前向传播
            output=model(test_data_x)
            #查找每一行中最大值对应的行标
            pre_label = torch.argmax(output, dim=1)

            test_correct += torch.sum(pre_label==test_data_y)

            test_num += test_data_x.size()[0]
    #计算准确率
    test_acc=test_correct.double().item()/test_num
    print("测试的准确率为:",test_acc)




if __name__ == '__main__':
    #加载模型
    model=LeNet()
    #加载到模型里
    model.load_state_dict(torch.load('Best_model.pth'))
    #加载测试数据集
    test_dataloader=test_data_process()
    #加载模型测试的函数
    #test_model_process(model,test_dataloader)

    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)


    classes=['T-short/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            test_data_x=test_data_x.to(device)
            test_data_y=test_data_y.to(device)

            model.eval()#验证模式
            output=model(test_data_x)
            pre_label = torch.argmax(output, dim=1)

            result = pre_label.item()#tensor转化为标量
            label = test_data_y.item()

            print("预测值:",classes[result],"-------","真实值:",classes[label])









