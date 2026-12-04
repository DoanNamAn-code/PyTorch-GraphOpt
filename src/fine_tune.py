import torch
import dataloader as loader
import torchvision.models as models
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR
def main():
    torch.manual_seed(2007)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet18(pretrained = True)
    num_epochs = 10
    criterion = torch.nn.CrossEntropyLoss()
    features = model.fc.in_features
    model.fc = torch.nn.Linear(features, 10)
    model.to(device)
    head_params = [p for n,p in model.named_parameters() if n.startswith('fc.')]
    backbone_params = [p for n,p in model.named_parameters() if not n.startswith('fc')]
    optimizer = torch.optim.AdamW([
         {"params": head_params, "lr": 1e-3},
         {"params": backbone_params, "lr": 1e-4},
    ], weight_decay= 1e-4)
    warm_up = LinearLR(optimizer, start_factor= 1e-3, end_factor=1, total_iters= 3) #Có 60 000 / 64 = 937 -38
    decay = CosineAnnealingLR(optimizer= optimizer, T_max= 7)
    scheduler = SequentialLR(
        optimizer= optimizer,
        schedulers= [ warm_up, decay],
        milestones= [3]
    )
    train_loader, val_loader = loader.get_dataloader()
    fine_tune(num_epochs, criterion, scheduler, optimizer, model, device, train_loader, val_loader)
def fine_tune(num_epochs, criterion, scheduler, optimizer, model, device, train_loader, val_loader):
    total_loss = 9999
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        for img,label in train_loader:
            img = img.to(device)
            label = label.to(device)
            out = model(img)
            _, pred = torch.max(out, 1)
            optimizer.zero_grad()
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * img.size(0)
            running_correct += torch.sum(pred == label.data)
        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = running_correct.double() / len(train_loader.dataset)
        with torch.no_grad():
            model.eval()
            running_loss = 0.0
            running_correct = 0
            for img,label in val_loader:
                    img = img.to(device)
                    label = label.to(device)
                    out = model(img)
                    loss = criterion(out, label)
                    _, pred = torch.max(out, 1)
                    running_loss += loss.item() * img.size(0)
                    running_correct += torch.sum(pred == label.data)
            val_loss = running_loss / len(val_loader.dataset)
            val_acc = running_correct.double() / len(val_loader.dataset)
            print('Epoch [{}/{}], train_loss: {:.4f}, train_acc: {:.4f}, val_loss: {:.4f}, val_acc: {:.4f}'.format(epoch+1, num_epochs, train_loss, train_acc, val_loss, val_acc))
        if val_loss < total_loss:
            total_loss = val_loss
            checkpoint = {
                'epoch': epoch+1,
                'model_state_dict': model.state_dict(),
                'val_loss': total_loss,
                'train_loss': train_loss
            }
            torch.save(checkpoint, "best.pth")
if __name__ == "__main__":
    main()
