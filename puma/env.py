import gym
from gym import spaces
import numpy as np
import torch
import logging
import random

logger = logging.getLogger(__name__)
class CustomEnv(gym.Env):
    def __init__(self, question_embeddings, annotator_embeddings, total_budget, annotator_cost, pu_model,check_table, train_dic, valid_set, get_reward_fn,cache_file_path,q,a,infer_llm, judge_llm, infer_sampling_params, judge_sampling_params,pair_embedding_cache,matching_score_cache,question_distance_cache):
        super(CustomEnv, self).__init__()

        # environment initialization
        self.question_embeddings = question_embeddings
        self.annotator_embeddings = annotator_embeddings
        self.current_unlabeled_set = {i: embedding for i, embedding in enumerate(self.question_embeddings)}
        self.labeled_set = []
        self.total_budget = total_budget
        self.remaining_budget = total_budget
        self.annotator_cost = annotator_cost
        self.usage_count = [0] * len(annotator_embeddings)
        self.total_weight_of_all_annotators = self.compute_total_weight()
        self.pu_model = pu_model
        self.pair_embeddings = []  # save pair embeddings
        self.wide_features = []  # save wide features
        self.steps_without_valid = 0
        self.q = q
        self.a = a
        self.pair_embedding_cache = pair_embedding_cache
        self.matching_score_cache = matching_score_cache
        self.question_distance_cache = question_distance_cache

        self.check_table = check_table
        self.train_dic = train_dic
        self.valid_set = valid_set
        self.get_reward = get_reward_fn  # reward function
        self.cache_file_path = cache_file_path
        self.infer_llm = infer_llm
        self.judge_llm = judge_llm
        self.infer_sampling_params = infer_sampling_params
        self.judge_sampling_params = judge_sampling_params



        # define action
        self.action_space = spaces.MultiDiscrete([len(self.current_unlabeled_set), len(self.annotator_embeddings)])
        self.observation_space = spaces.Dict({
            "pair_embeddings": spaces.Box(low=-np.inf, high=np.inf, shape=(len(self.current_unlabeled_set), len(self.annotator_embeddings), len(question_embeddings[0]) + len(annotator_embeddings[0])), dtype=np.float32),
            "wide_features": spaces.Box(low=-np.inf, high=np.inf, shape=(len(self.current_unlabeled_set), len(self.annotator_embeddings), 4), dtype=np.float32),
            "remaining_budget": spaces.Box(low=0, high=total_budget, shape=(1,), dtype=np.float32),
            "usage_count": spaces.Box(low=0, high=np.inf, shape=(len(annotator_embeddings),), dtype=np.int32)
        })

    def compute_total_weight(self):
        total_weight = 0.0
        for cost, usage in zip(self.annotator_cost, self.usage_count):
            if self.remaining_budget >= cost:
                weight = (self.remaining_budget / cost) * (1 - usage)
                total_weight += max(0, weight)
        return total_weight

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


    def compute_wide_features(self, question_idx, annotator_idx,pair_embedding, matching_score):
        question_embedding = self.question_embeddings[question_idx]
        # annotator_embedding = self.annotator_embeddings[annotator_idx]

        # pair_embedding, matching_score = self.get_model_outputs(question_embedding, annotator_embedding)

        # Wide Features
        sampling_prob = (self.remaining_budget / self.annotator_cost[annotator_idx]) * (1 - 0.1 * self.usage_count[annotator_idx])
        sampling_prob /= self.total_weight_of_all_annotators if self.total_weight_of_all_annotators > 0 else 1

        diversity = 1.0
        if self.labeled_set:
            # diversity = min([torch.norm(torch.tensor(question_embedding) - torch.tensor(labeled_q)).item() for labeled_q in self.labeled_set])
             diversity = min([self.question_distance_cache[(question_idx, labeled_idx)] for labeled_idx in self.labeled_set])

        normalized_budget = self.remaining_budget / self.total_budget

        wide_features = torch.tensor([
            sampling_prob,
            diversity,
            matching_score.item(),
            normalized_budget
        ], dtype=torch.float32)

        return pair_embedding, wide_features

    def reset(self):
        self.current_unlabeled_set = {i: embedding for i, embedding in enumerate(self.question_embeddings)}
        self.labeled_set = []
        self.remaining_budget = self.total_budget
        self.usage_count = [0] * len(self.annotator_embeddings)
        self.total_weight_of_all_annotators = self.compute_total_weight()

        # Compute pair embeddings and wide features for all pairs
        self.pair_embeddings = []
        self.wide_features = []
        for question_idx in self.current_unlabeled_set:
            question_pairs = []
            wide_features_for_question = []
            for annotator_idx in range(len(self.annotator_embeddings)):
                pair_embedding = self.pair_embedding_cache[(question_idx, annotator_idx)]
                matching_score = self.matching_score_cache[(question_idx, annotator_idx)]
                pair_embedding, wide_feature = self.compute_wide_features(question_idx, annotator_idx, pair_embedding, matching_score)
                question_pairs.append(pair_embedding.numpy())
                wide_features_for_question.append(wide_feature.numpy())
            self.pair_embeddings.append(question_pairs)
            self.wide_features.append(wide_features_for_question)

        return self._get_observation()

    def _get_observation(self):
        return {
            "pair_embeddings": np.array(self.pair_embeddings, dtype=np.float32),
            "wide_features": np.array(self.wide_features, dtype=np.float32),
            "remaining_budget": np.array([self.remaining_budget], dtype=np.float32),
            "usage_count": np.array(self.usage_count, dtype=np.int32)
        }

    def step(self, actions,check_table):
        context_qa_pairs = [(self.q[i],self.a[j]) for i,j in actions]
        real_answer = []
        context = []
        for i,j in context_qa_pairs:
            if (check_table[(check_table["question"]==i) & (check_table["annotator"]==j)]["score"]==1).any():
                context.append((i,j))
                real_answer.append((i, self.train_dic[i]))
            elif (check_table[(check_table["question"]==i) & (check_table["annotator"]==j)]["score"]==0.5).any():
                if random.random()<0.5:
                    context.append((i,j))
                    real_answer.append((i, self.train_dic[i]))
        cost = sum([self.annotator_cost[j] for i,j in actions])
        logger.info(real_answer)




        performance_gain = self.get_reward(real_answer,self.valid_set,self.cache_file_path,self.infer_llm, self.infer_sampling_params)
        # performance_gain = self.simulate_performance_gain()  # Simulate performance gain
        reward = performance_gain/cost

     
        if len(context) == 0:
            self.steps_without_valid += 1
            penalty = -0.1 * self.steps_without_valid
        else:
            self.steps_without_valid = 0
            penalty = 0

        total_reward = reward + penalty


        logger.info(f"Valid annotation number is:\n {len(context)}")
        logger.info(f"Cost in this round is:\n {cost}")
        logger.info(f"Performance gain is:\n {performance_gain}")
        logger.info(f"Reward is:\n {reward}")
        logger.info(f"Penalty is:\n {penalty}")
        logger.info(f"Total reward is:\n {total_reward}")


        for question_idx, annotator_idx in actions:
            if question_idx not in self.current_unlabeled_set:
                raise ValueError(f"Question index {question_idx} not found in current_unlabeled_set!")

            # Update labeled_set and remove from current_unlabeled_set
            # self.labeled_set.append(self.current_unlabeled_set[question_idx])
            self.labeled_set.append(question_idx)
            del self.current_unlabeled_set[question_idx]  # Remove by key

            # Deduct cost and update usage count
            cost = self.annotator_cost[annotator_idx]
            if self.remaining_budget >= cost:
                self.remaining_budget -= cost
                self.usage_count[annotator_idx] += 1
            else:
                self.remaining_budget -= cost

        self.total_weight_of_all_annotators = self.compute_total_weight()

        # Update embeddings and features
        self.pair_embeddings = []
        self.wide_features = []
        for question_idx in self.current_unlabeled_set.keys():
            question_pairs = []
            wide_features_for_question = []
            for annotator_idx in range(len(self.annotator_embeddings)):
                pair_embedding = self.pair_embedding_cache[(question_idx, annotator_idx)]
                matching_score = self.matching_score_cache[(question_idx, annotator_idx)]
                pair_embedding, wide_feature = self.compute_wide_features(question_idx, annotator_idx, pair_embedding, matching_score)
                question_pairs.append(pair_embedding.numpy())
                wide_features_for_question.append(wide_feature.numpy())
            self.pair_embeddings.append(question_pairs)
            self.wide_features.append(wide_features_for_question)

        done = self.remaining_budget <= 0 or len(self.current_unlabeled_set) == 0
        logger.info(f"Remaining budget is:\n {self.remaining_budget}")
        logger.info(f"Stop or not:\n {done}")

        return self._get_observation(), total_reward, done, {}
