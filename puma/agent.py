import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import logging
from collections import deque
import tqdm
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class DQNNetwork(nn.Module):
    def __init__(self, pair_dim, wide_dim, hidden_dim):
        super(DQNNetwork, self).__init__()
        self.deep_fc1 = nn.Linear(pair_dim, hidden_dim)
        self.deep_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.wide_fc1 = nn.Linear(wide_dim, hidden_dim // 2)
        self.wide_fc2 = nn.Linear(hidden_dim // 2, hidden_dim // 2)
        self.combined_fc1 = nn.Linear(hidden_dim + (hidden_dim // 2), hidden_dim)
        self.combined_fc2 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()

    def forward(self, deep_features, wide_features):
        deep_out = self.relu(self.deep_fc1(deep_features))
        deep_out = self.relu(self.deep_fc2(deep_out))
        wide_out = self.relu(self.wide_fc1(wide_features))
        wide_out = self.relu(self.wide_fc2(wide_out))
        combined = torch.cat([deep_out, wide_out], dim=-1)
        combined_out = self.relu(self.combined_fc1(combined))
        return self.combined_fc2(combined_out)

class PriorityReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = []
        self.priorities = []
        self.capacity = capacity
        
    def add(self, experience, is_positive):
        priority = 1.0 if is_positive else 0.3
        if len(self.buffer) >= self.capacity:
            # remove low priority
            min_idx = np.argmin(self.priorities)
            del self.buffer[min_idx]
            del self.priorities[min_idx]
        self.buffer.append(experience)
        self.priorities.append(priority)
        
    def sample(self, batch_size):
        probs = np.array(self.priorities) / np.sum(self.priorities)
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        return [self.buffer[i] for i in indices]

class MultiAgentDQN:
    def __init__(self, num_agents, pair_dim, wide_dim, hidden_dim, learning_rate, gamma, epsilon, epsilon_decay, epsilon_min,pu_model,capacity):
        self.agents = [
            {
                "network": DQNNetwork(pair_dim, wide_dim, hidden_dim),
                "target_network": DQNNetwork(pair_dim, wide_dim, hidden_dim),
                "optimizer": optim.Adam(DQNNetwork(pair_dim, wide_dim, hidden_dim).parameters(), lr=learning_rate),
                "latest_confidence": 0.2
            }
            for _ in range(num_agents)
        ]
        self.replay_buffer = PriorityReplayBuffer(capacity=capacity)
        for agent in self.agents:
            agent["target_network"].load_state_dict(agent["network"].state_dict())
        self.gamma = gamma
        self.num_agents = num_agents
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.high_confidence_pairs = None
        self.curriculum_phase = 0
        self.pu_model = pu_model
        self.pair_dim =  pair_dim
        self.wide_dim = wide_dim
        self.hidden_dim = hidden_dim



    def get_model_outputs(self,attention_model, question_embedding, annotator_embedding):
        with torch.no_grad():

            question_emb = attention_model.input_projection(torch.tensor(question_embedding, dtype=torch.float32)).squeeze(0)
            annotator_emb = attention_model.input_projection(torch.tensor(annotator_embedding, dtype=torch.float32)).squeeze(0)


            print("question_emb shape:", question_emb.shape)
            print("annotator_emb shape:", annotator_emb.shape)

           
            x = torch.stack([question_emb, annotator_emb], dim=1)  # (1, 2, hidden_dim)

           
            x = attention_model.transformer_encoder(x)  # (1, 2, hidden_dim)

            
            question_out = x[:, 0, :]  # (1, hidden_dim)
            annotator_out = x[:, 1, :]  # (1, hidden_dim)

           
            combined_embedding = torch.cat([question_out, annotator_out], dim=-1)  # (1, hidden_dim * 2)

            
            last_hidden_layer = combined_embedding
            for i in range(len(attention_model.matching_layer) - 1):
                last_hidden_layer = attention_model.matching_layer[i](last_hidden_layer)

        
            final_score = attention_model.matching_layer[-1](last_hidden_layer)
            final_score = torch.sigmoid(final_score)

        return last_hidden_layer, final_score


    
    def init_high_confidence_pairs(self, question_emb, annotator_emb, threshold=0.8):
        
        self.high_confidence_pairs = []
        for q_idx in tqdm.tqdm(question_emb.keys()):
            for a_idx in annotator_emb.keys():
                _, score = self.get_model_outputs(self.pu_model,
                    torch.tensor(question_emb[q_idx]),
                    torch.tensor(annotator_emb[a_idx])
                )
                if score > threshold:
                    self.high_confidence_pairs.append((q_idx, a_idx))
        logger.info(f"Loaded {len(self.high_confidence_pairs)} high-confidence pairs")

    def curriculum_schedule(self, episode, total_episodes):
       
        self.curriculum_phase = min(episode // (total_episodes//3), 2)
    def explore_action(self, unlabeled_set, annotator_ids, selected_questions):
      
       
        if self.curriculum_phase == 0 and self.high_confidence_pairs:
            valid_pairs = [p for p in self.high_confidence_pairs 
                          if p[0] in unlabeled_set and p[0] not in selected_questions]
            if valid_pairs:
                return random.choice(valid_pairs)
        
       
        available_questions = [qid for qid in unlabeled_set if qid not in selected_questions]
        if not available_questions:
            return None, None
        return (
            random.choice(available_questions),
            random.choice(annotator_ids)
        )
    
    def exploit_action(self, agent_idx, deep_features, wide_features,selected_questions,question_ids,annotator_ids):
        
        deep_features = deep_features.view(-1, deep_features.size(-1))
        wide_features = wide_features.view(-1, wide_features.size(-1))
        q_values = self.agents[agent_idx]["network"](deep_features, wide_features)
        self.agents[agent_idx]["latest_confidence"] = torch.sigmoid(q_values).mean().item()
        sorted_indices = torch.argsort(q_values.view(-1), descending=True).tolist()

        question_idx, annotator_idx = None, None
        for flat_idx in sorted_indices:
            candidate_question = question_ids[flat_idx // len(annotator_ids)]
            if candidate_question not in selected_questions:
                question_idx = candidate_question
                annotator_idx = flat_idx % len(annotator_ids)
                break
        return question_idx, annotator_idx
    

    def act(self, agent_idx, deep_features, wide_features, unlabeled_set, annotator_embeddings, selected_questions):
        question_ids = list(unlabeled_set.keys())
        annotator_ids = list(range(len(annotator_embeddings)))
        if "latest_confidence" not in self.agents[agent_idx]:
            raise KeyError(f"Agent {agent_idx} does not have 'latest_confidence' key! Current keys: {self.agents[agent_idx].keys()}")

        dynamic_epsilon = self.epsilon * (1.2 - self.agents[agent_idx]["latest_confidence"])
        dynamic_epsilon = np.clip(dynamic_epsilon, self.epsilon_min, 1.0)


        if np.random.rand() <= dynamic_epsilon:
            return self.explore_action(unlabeled_set, annotator_ids, selected_questions)
        else:
            return self.exploit_action(agent_idx,deep_features, wide_features, selected_questions,question_ids,annotator_ids)



    def memorize(self, state, action, reward, next_state, done, original_to_state_idx):

        is_positive = reward > 0  
        self.replay_buffer.add((state, action, reward, next_state, done, original_to_state_idx), is_positive)



    def replay(self, batch_size):
        def pad_tensor(tensor, max_len, pad_value=0):
            """

            """
            tensor = torch.tensor(tensor, dtype=torch.float32)  
            
            current_len = tensor.shape[0]  
            pad_size = max(0, max_len - current_len)  

            if pad_size == 0:
                return tensor 

            pad_shape = (pad_size, *tensor.shape[1:])  
            pad_tensor = torch.full(pad_shape, pad_value, dtype=torch.float32) 

            return torch.cat([tensor, pad_tensor], dim=0) 

        if len(self.replay_buffer.buffer) < batch_size:
            return
        
        logger.info("Start training the multi-agent model")
        minibatch = self.replay_buffer.sample(batch_size)
        device = next(self.agents[0]["network"].parameters()).device

      
        max_qa_pairs = max([s["pair_embeddings"].shape[0] for s, _, _, _, _, _ in minibatch])

   
        states_deep = []
        states_wide = []
        next_states_deep = []
        next_states_wide = []
        for s, _, _, ns, _, _ in minibatch:
      
            padded_s_deep = pad_tensor(s["pair_embeddings"], max_qa_pairs)
            padded_s_wide = pad_tensor(s["wide_features"], max_qa_pairs)
            states_deep.append(torch.tensor(padded_s_deep, dtype=torch.float32, device=device))
            states_wide.append(torch.tensor(padded_s_wide, dtype=torch.float32, device=device))
            
   
            padded_ns_deep = pad_tensor(ns["pair_embeddings"], max_qa_pairs)
            padded_ns_wide = pad_tensor(ns["wide_features"], max_qa_pairs)
            next_states_deep.append(torch.tensor(padded_ns_deep, dtype=torch.float32, device=device))
            next_states_wide.append(torch.tensor(padded_ns_wide, dtype=torch.float32, device=device))
        
        states_deep = torch.stack(states_deep).squeeze(-2)
        states_wide = torch.stack(states_wide)
        next_states_deep = torch.stack(next_states_deep).squeeze(-2)
        next_states_wide = torch.stack(next_states_wide)
        
        rewards = torch.tensor([r for _, _, r, _, _, _ in minibatch], dtype=torch.float32, device=device)
        dones = torch.tensor([d for _, _, _, _, d, _ in minibatch], dtype=torch.float32, device=device)
        actions = [a for _, a, _, _, _, _ in minibatch]
        original_to_state_indices = [idx for _, _, _, _, _, idx in minibatch]


        for agent_id, agent in tqdm.tqdm(enumerate(self.agents),total = len(self.agents),desc="Training agents network"):
            agent_actions = [action[agent_id] for action in actions]
            
            with torch.no_grad():
                next_q_values = agent["target_network"](next_states_deep, next_states_wide)
                # logger.info(f"Next Q values {next_q_values.shape}")
                max_next_q = torch.amax(next_q_values, dim=(1,2),keepdim=True)
                # logger.info(f"Max Q values {max_next_q.shape}")
                max_next_q = max_next_q.squeeze(2).squeeze(2)
                # logger.info(f"Max Q values {max_next_q.shape}")
                # logger.info(f"rewards {rewards.shape}")
                targets = rewards.unsqueeze(-1) + self.gamma * max_next_q * (1 - dones.unsqueeze(-1))
                # logger.info(f"targets size {targets.shape}")
                

            current_q = agent["network"](states_deep, states_wide)

            target_f = current_q.clone()

            batch_indices = []
            question_indices = []
            annotator_indices = []

            for batch_idx in range(batch_size):
                action_q, action_a = agent_actions[batch_idx]
                original_to_state_idx = original_to_state_indices[batch_idx]

                if action_q not in original_to_state_idx:
                    logger.warning(f"Agent {agent_id}: invalid index {action_q}")
                    continue

               
                state_question_idx = original_to_state_idx[action_q]  
                state_annotator_idx = action_a 

            
                batch_indices.append(batch_idx)
                question_indices.append(state_question_idx)
                annotator_indices.append(state_annotator_idx)


         
            if batch_indices:
                batch_indices = torch.tensor(batch_indices, device=device)
                question_indices = torch.tensor(question_indices, device=device)
                annotator_indices = torch.tensor(annotator_indices, device=device)

                # logger.info(f"batch indice size {batch_indices.shape}")
                # logger.info(f"question size {question_indices.shape}")
                # logger.info(f"annotator size {annotator_indices.shape}")

                target_f[batch_indices, question_indices, annotator_indices, :] = targets


            loss = nn.MSELoss()(current_q, target_f)
            agent["optimizer"].zero_grad()
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(agent["network"].parameters(), 10.0)
            agent["optimizer"].step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        logger.info(f"training completed，Loss: {loss.item()}")




    def save_model(self, file_path="../multi_agent_model/multi_agent_dqn.pth"):
        checkpoint = {
            "num_agents": self.num_agents,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
            "learning_rate": self.learning_rate,
            "agents": [
                {
                    "network": agent["network"].state_dict(),
                    "target_network": agent["target_network"].state_dict(),
                    "optimizer": agent["optimizer"].state_dict(),
                    "latest_confidence" : agent["latest_confidence"]
                }
                for agent in self.agents
            ]
        }
        torch.save(checkpoint, file_path)
        logger.info(f"Model saved to {file_path}")

    def load_model(self,  file_path="./multi_agent_model/multi_agent_dqn.pth"):
        checkpoint = torch.load(file_path)
        self.num_agents = checkpoint["num_agents"]
        self.gamma = checkpoint["gamma"]
        self.epsilon = checkpoint["epsilon"]
        self.epsilon_decay = checkpoint["epsilon_decay"]
        self.epsilon_min = checkpoint["epsilon_min"]
        self.learning_rate = checkpoint["learning_rate"]

        self.agents = []
        for agent_data in checkpoint["agents"]:
            agent = {
                "network": DQNNetwork(self.pair_dim, self.wide_dim, self.hidden_dim),
                "target_network": DQNNetwork(self.pair_dim, self.wide_dim, self.hidden_dim),
                "optimizer": optim.Adam(DQNNetwork(self.pair_dim, self.wide_dim, self.hidden_dim).parameters(), lr=self.learning_rate),
                "latest_confidence": agent_data["latest_confidence"]
            }
            agent["network"].load_state_dict(agent_data["network"])
            agent["target_network"].load_state_dict(agent_data["target_network"])
            agent["optimizer"].load_state_dict(agent_data["optimizer"])
            self.agents.append(agent)

        logger.info(f"Model loaded from {file_path}")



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
