import torchvision, torchvision.transforms as transform, torch
torch.manual_seed(2007)
def get_dataloader():
    trainset = torchvision.datasets.CIFAR10(
        root = 'data',
        train= True,
        transform= transform.Compose([
            transform.Resize(96),
            transform.RandomCrop(96, padding=12),
            transform.ColorJitter(0.3,0.3,0.3,0.3),
            transform.RandomHorizontalFlip(0.4),
            transform.ToTensor(),
            transform.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225)),
        ]),
        download= True
    )
    testset = torchvision.datasets.CIFAR10(
        root = 'data',
        train= False,
        transform= transform.Compose([
            transform.Resize(96),
            transform.ToTensor(),
            transform.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225))
        ]),
        download= True
    )
    train_loader = torch.utils.data.DataLoader(
        dataset= trainset,
        batch_size= 64,
        shuffle= True,
        num_workers= 2,
        pin_memory= True
    )
    val_loader = torch.utils.data.DataLoader(
        dataset= testset,
        batch_size= 64,
        shuffle= False,
        num_workers= 2,
        pin_memory= True
    )
    return train_loader, val_loader
#Bạn muốn tôi giải thích cách kiểm tra tốc độ và mức ăn VRAM khi chạy thử 1 epoch đầu tiên không?