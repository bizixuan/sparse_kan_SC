import sys, os

sys.path.append(r"/home/bzx/Desktop/sparse_kan_SC")
from src.efficient_kan import KAN
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import random
import shutil
from cost import anchor_affinity, squared_distance, mkmeans, cluster_acc, adjusted_rand_index_torch, \
    normalized_mutual_info_score_torch, run_dbscan
from tiny_image import TinyImageNet

os.environ["CUDA_VISIBLE_DEVICES"] = '1'


transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

set_seed(42)

data_dir = 'your_dir/tiny-imagenet-200/'

trainset = TinyImageNet(data_dir, train=True, transform=transform)
valset = TinyImageNet(data_dir, train=False, transform=transform)

batch_size = 256
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,drop_last=True)
valloader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


model = KAN([64 * 64 * 3, 1024, 512, 256, 200])
device = torch.device("cuda")
model.to(device)


optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

best_accuracy = 0
best_adi = 0
best_nmi = 0
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    with tqdm(trainloader) as pbar:
        for i, (images, labels) in enumerate(pbar):
            images = images.view(-1, 64 * 64 * 3).to(device)
            optimizer.zero_grad()

            output = model(images)
            n_nbrs = 5
            AffinityMatrix = anchor_affinity(images, n_nbrs=n_nbrs).to(device)
            DYY = squared_distance(output).to(device)
            loss = (torch.sum(AffinityMatrix * DYY) / batch_size).to(device)


            loss.backward()
            optimizer.step()


            y_pred = mkmeans(output, 200, niter=100, batch_size=256, device=device)

            accuracy = cluster_acc(labels, y_pred)
            nmi = normalized_mutual_info_score_torch(labels, y_pred)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_nmi = nmi

            pbar.set_postfix(loss=loss.item(), accuracy=accuracy.item(), lr=optimizer.param_groups[0]['lr'])

    model.eval()
    
    with torch.no_grad():
        for images, labels in valloader:
            images = images.view(-1, 64 * 64 * 3).to(device)
            output = model(images)
            y_pred = mkmeans(output, 200, niter=100, batch_size=256, device=device)
    
            val_accuracy = cluster_acc(labels, y_pred)
            val_nmi = normalized_mutual_info_score_torch(labels, y_pred)
    
    val_accuracy /= len(valloader)
    val_nmi /= len(valloader)
    
    print(f'Epoch {epoch + 1}/{10} - Test: Accuracy: {val_accuracy}, NMI: {val_nmi}')
    scheduler.step()