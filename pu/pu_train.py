from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging
import argparse
import pandas as pd
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import Adam
import shutil
import pu_model
import pu_loss
import pu_dataset
from sklearn.metrics import classification_report
from sklearn import metrics
import math
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
import pickle



PULoss = pu_loss.PULoss
PUdata = pu_dataset.PUdata
PNdata = pu_dataset.PNdata
PUdata_tower = pu_dataset.PUdata_tower
PNdata_tower = pu_dataset.PNdata_tower

#from model import PUModel
#from loss import PULoss
#from dataset import PU_MNIST, PN_MNIST


logging.basicConfig(format = '%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt = '%m/%d/%Y %H:%M:%S',
                    level = logging.INFO)
logger = logging.getLogger(__name__)

def train(args, model, device, train_loader, optimizer, prior, epoch,nnpu,scheduler):
    model.train()
    tr_loss = 0
    for batch_idx, (question_emb,graph_emb,annotator_emb, target) in enumerate(train_loader):
        print(question_emb.shape)
        question_emb,graph_emb,annotator_emb, target = question_emb.to(device),graph_emb.to(device),annotator_emb.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(question_emb.float(), annotator_emb.float())

        loss_fct = PULoss(prior = prior,nnpu = nnpu)
        loss = loss_fct(output.view(-1), target.type(torch.float))
        tr_loss += loss.item()

        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(question_emb), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
    scheduler.step()
    print("Train loss: ", tr_loss)





def main():
    parser = argparse.ArgumentParser()

    ## Required parameters
    parser.add_argument("--dataset", "-d",
                        default="pubmed",
                        type=str,
                        choices=['pubmed', 'nsl_kdd',"diabetes"],
                        help="dataset to train and test model")
    parser.add_argument("--nnpu",
                        action='store_false',
                        help="Whether to us non-negative pu-learning risk estimator.")
    parser.add_argument("--train_batch_size",
                        default=10000,
                        type=int,
                        help="Total batch size for training.")
    parser.add_argument("--eval_batch_size",
                        default=100,
                        type=int,
                        help="Total batch size for eval.")
    parser.add_argument("--learning_rate",
                        default=1e-4,
                        type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--prior",
                        default=0.2,
                        type=float,
                        help="The class prior")
    parser.add_argument("--num_train_epochs","-e",
                        default=30,
                        type=int,
                        help="Total number of training epochs to perform.")
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--log-interval', type=int, default=1, metavar='N',
                    help='how many batches to wait before logging training status')
    args = parser.parse_args()

    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"device is {device}")

    with open('../data/training_question_embeddings.pkl', 'rb') as file:
        question_embedding = pickle.load(file)
    with open("../data/human_question_embeddings.pkl", 'rb') as file:
        question_embedding2 = pickle.load(file)
    
    for key,value in question_embedding2.items():
        question_embedding[key] = value


    with open('../data/training_question_graph_embeddings.pkl', 'rb') as file:
        graph_embedding = pickle.load(file)
    with open('../data/author_embeddings.pkl', 'rb') as file:
        author_embedding = pickle.load(file)
    with open("../data/human_embeddings.pkl", 'rb') as file:
        humam_embedding = pickle.load(file)
    
    for key,value in humam_embedding.items():
        author_embedding[key] = value

    for key, value in graph_embedding.items():
        if isinstance(value, np.float64):
            graph_embedding[key] = question_embedding[key]

    def get_embeddings(x_data):
        question_array = np.array(x_data['question'].apply(lambda x: question_embedding[x]).tolist())
        question_array = np.expand_dims(question_array, axis=1)
        graph_array = np.array(x_data['question'].apply(lambda x: graph_embedding[x]).tolist())
        graph_array = np.expand_dims(graph_array, axis=1)
        annotator_array = np.array(x_data['annotator'].apply(lambda x: author_embedding[x]).tolist())
        annotator_array = np.expand_dims(annotator_array, axis=1)

        concatenated_array = np.concatenate((question_array,graph_array, annotator_array), axis=2)
        print("Shape of concatenated array:", concatenated_array.shape)
        return concatenated_array

    if args.dataset=="pubmed":
        train_set = PUdata_tower(csv_file="../data/pu_train_final.csv", question_embedding= question_embedding,graph_embedding=graph_embedding,author_embedding=author_embedding)
     


    dim = np.prod(list(train_set.x_data.shape[1:]))
    out_path = "../pu_result_final"
    if not os.path.exists(out_path):
        os.makedirs(out_path)

    output_model_file = os.path.join(out_path, "pytorch_model.bin")






    model = pu_model.AttentionMatchingModel(4096,300,4,0.5).to(device).float()
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=10000, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=True)
    # prior = train_set.get_prior()
    prior = args.prior
    optimizer = Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.005)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    nnpu = args.nnpu
    for epoch in range(1, args.num_train_epochs + 1):
        train(args, model, device, train_loader, optimizer, prior, epoch,nnpu,scheduler)


    torch.save(model.state_dict(), output_model_file)

if __name__ == "__main__":
    main()
