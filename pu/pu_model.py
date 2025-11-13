import torch
from torch import nn
import torch.nn.functional as F


import pu_loss
PULoss = pu_loss.PULoss


class PUModel(nn.Module):
   """
   Basic Multi-layer perceptron as described in "Positive-Unlabeled Learning with Non-Negative Risk Estimator"
   """
   def __init__(self,dim):
        super(PUModel, self).__init__()
        self.fc1 = nn.Linear(dim,2048, bias=False)
        self.bn1 = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048,300, bias=False)
        self.bn2 = nn.BatchNorm1d(300)
        self.fc3 = nn.Linear(300,300, bias=False)
        self.bn3 = nn.BatchNorm1d(300)
        self.fc4 = nn.Linear(300,300, bias=False)
        self.bn4 = nn.BatchNorm1d(300)
        self.fc5 = nn.Linear(300,1)

   def forward(self, x):
        #x =x.clone().detach()
        x = x.view(x.size()[0], -1)
        x = x.reshape(x.shape[0],-1)
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.fc3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.fc4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.fc5(x)
        x = torch.sigmoid(x)
        return x



import torch
from torch import nn
import torch.nn.functional as F


class TwoTowerModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=300, dropout_rate=0.5):
        super(TwoTowerModel, self).__init__()
        
        # Question Tower
        self.question_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim, bias=False),
            # nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        # Annotator Tower
        self.annotator_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim, bias=False),
            # nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        # Interaction Layer
        self.interaction_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim, bias=False),
            # nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(),
            nn.Linear(hidden_dim, 100, bias=False),
            nn.BatchNorm1d(100),
            nn.ReLU(),

            nn.Linear(100, 1)
        )
    
    def forward(self, question, annotator):
        # Process question embedding through the question tower
        question_embedding = self.question_tower(question)
        # question = question.squeeze(1) 
        # annotator = annotator.squeeze(1)
        
        # Process annotator embedding through the annotator tower
        annotator_embedding = self.annotator_tower(annotator)
        
        # Concatenate the two embeddings
        combined_embedding = torch.cat([question_embedding, annotator_embedding], dim=-1)
        
        # Interaction layer to predict matching score
        score = self.interaction_layer(combined_embedding)
        score = torch.sigmoid(score)
        return score


import torch
from torch import nn
import torch.nn.functional as F

class AttentionMatchingModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=300, num_heads=4, dropout_rate=0.5):
        super(AttentionMatchingModel, self).__init__()

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout_rate,
            batch_first=True  
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

      
        self.input_projection = nn.Linear(input_dim, hidden_dim)

       
        self.matching_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, 100, bias=False),  
            nn.BatchNorm1d(100),
            nn.ReLU(),
            nn.Linear(100, 1)
        )

    def forward(self, question, annotator):
 
        question_emb = self.input_projection(question)  # (batch_size, hidden_dim)
        annotator_emb = self.input_projection(annotator)  # (batch_size, hidden_dim)

    
        x = torch.stack([question_emb, annotator_emb], dim=1)  # (batch_size, 2, hidden_dim)

      
        x = self.transformer_encoder(x)  # (batch_size, 2, hidden_dim)

       
        question_out = x[:, 0, :]  # (batch_size, hidden_dim)
        annotator_out = x[:, 1, :]  # (batch_size, hidden_dim)

      
        combined_embedding = torch.cat([question_out, annotator_out], dim=-1)  # (batch_size, hidden_dim * 2)


        score = self.matching_layer(combined_embedding)
        score = torch.sigmoid(score)

        return score
