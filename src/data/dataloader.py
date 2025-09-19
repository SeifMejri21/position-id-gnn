import sys
sys.path.append("C:/Users/Administrator/PycharmProjects/position-id-gnn")
import numpy as np
import cv2
from tqdm import tqdm
from src.utils.helpers import read_json, save_json, avg_lst
from src.utils.consts import ROLE_TO_IDX

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
import numpy as np

import random
random.seed(42)

def data_cleaner():
    """ Prepares a global index of (match_id, frame_id) to sample from. You can skip frames here if needed. """
    matches = read_json("C:/Users/Administrator/PycharmProjects/position-id-gnn/data/matches.json")
    all_matches_data = {}
    for match in tqdm(matches):
        clean_tracking_data = read_json(f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/matches/{match['id']}/clean_tracking_data.json")
        all_matches_data[match['id']] = []
        tracking_data = clean_tracking_data['tracking_data']
        teams = clean_tracking_data['teams']
        players = clean_tracking_data['players']
        ball = clean_tracking_data['ball']
        n_frames = len(tracking_data)
        teams_x_p1, teams_x_p2 = {"home": [], "away": [] }, {"home": [], "away": [] }
        for frame in tracking_data:
            period = frame['period']
            for pl in frame['data']:
                temp_coords = (round(pl['x']) , round(pl['y']))
                if 'z' in list(pl.keys()): continue                    
                else:
                    if 'trackable_object' in list(pl.keys()):
                        if str(pl['trackable_object']) in list(players.keys()):
                            team_id = players[str(pl['trackable_object'])]['team_id']
                            home_away = teams[str(team_id)]['type']
                            if period == 1: teams_x_p1[home_away].append(temp_coords[0])
                            if period == 2:  teams_x_p2[home_away].append(temp_coords[0])
        # print(f"teams_x_p1: home: {round(avg_lst(teams_x_p1['home']), 2)} || away: {round(avg_lst(teams_x_p1['away']), 2)} || ")
        # print(f"teams_x_p2: home: {round(avg_lst(teams_x_p2['home']), 2)} || away: {round(avg_lst(teams_x_p2['away']), 2)} || ")
        if (avg_lst(teams_x_p1['home']) > avg_lst(teams_x_p1['away'])) and  (avg_lst(teams_x_p2['home']) < avg_lst(teams_x_p2['away'])): side_attack  = {1: {"home": False, "away": True }, 2: {"home": True, "away": False }, }
        else: side_attack  = {1: {"home": True, "away": False }, 2: {"home": False, "away": True } }
        print("side_attack: ", side_attack)
        for frame in tqdm(tracking_data):
            frame_data = {"home_players": [], "away_players": [], "home_ball": None, "away_ball": None, "frame": frame['frame']}
            period = frame['period']
            if period is not None:
                temp_ball = None
                for pl in frame['data']:
                    temp_coords = (pl['x'] , pl['y'])
                    if 'z' in list(pl.keys()): 
                        temp_ball = temp_coords
                    else:
                        if 'trackable_object' in list(pl.keys()):
                            if str(pl['trackable_object']) in list(players.keys()):
                                team_id = players[str(pl['trackable_object'])]['team_id']
                                home_away = teams[str(team_id)]['type']
                                pl_nb = players[str(pl['trackable_object'])]['number']
                                pl_position = players[str(pl['trackable_object'])]['position']
                                pl_side_attack = side_attack[period][home_away]
                                # if not pl_side_attack: temp_coords = (-temp_coords[0], -temp_coords[1])
                                if pl_side_attack: temp_coords = frame_data[f'{home_away}_players'].append({"position": pl_position, 'nb': pl_nb, 'coords': temp_coords})
                if temp_ball is not None:
                    for side in ['home', 'away']:
                        ball_side_attack = side_attack[period][side]
                        # if not ball_side_attack: temp_ball = (-temp_ball[0], -temp_ball[1])
                        if ball_side_attack: frame_data[f'{side}_ball']= {'coords': temp_ball}
                all_matches_data[match['id']].append(frame_data)
        print('='*160)
        save_json(all_matches_data, f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/training_data/training_data.json")

# data_cleaner()


def load_clean_dataset(min_nodes_per_graph= 5):
    all_dataset = []
    all_matches_data = read_json(f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/training_data/training_data.json")
    for key in ['4039', '3749', '3518', '3442', '2841', '2440', '2417', '2269', '2068']:
        for idx, frame in enumerate(all_matches_data[key]): 
            home_players = [el for el in frame['home_players'] if el['position'] != "SUB"]
            away_players = [el for el in frame['away_players'] if el['position'] != "SUB"]
            if len(home_players)>=min_nodes_per_graph :
                all_dataset.append({"players": home_players, "ball": frame['home_ball'] })
            if len(away_players)>=min_nodes_per_graph :
                all_dataset.append({"players": away_players, "ball": frame['away_ball'] })
                # if frame['home_ball'] is not None:   # print(key, idx)
    leny = len(all_dataset)
    print("all_dataset: ", leny)
    random.shuffle(all_dataset)
    return all_dataset

def prepare_clean_dataset(all_dataset, test_split = 0.2, valid_split=0.2, max_len=None):
    if not max_len is None:      
        all_dataset = random.sample(all_dataset, max_len) #
        # all_dataset = all_dataset[:max_len]
    leny = len(all_dataset)
    print("all_dataset: ", leny)
    test_idx = int((1-test_split)*leny)
    valid_idx = int((1-test_split-valid_split)*leny)
    train_split = all_dataset[:valid_idx]
    valid_split = all_dataset[valid_idx:test_idx]
    test_split = all_dataset[test_idx:]
    print("train_split: ", len(train_split))
    print("valid_split: ", len(valid_split))
    print("test_split: ", len(test_split))
    return train_split, valid_split, test_split


###  GNNDataset
class GNNDataset(Dataset):
    def __init__(self, data_list,use_ball=True, frame_skip=10, display=False):
        self.dataset = data_list
        self.use_ball = use_ball
        self.frame_skip = frame_skip
        self.display = display
        if display:
            import glob, os
            folder = r"C:\Users\Administrator\PycharmProjects\position-id-gnn\data\display_graphs"
            for file in glob.glob(os.path.join(folder, "*")):
                if os.path.isfile(file):
                    os.remove(file)

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def draw_point(img, pt, pos, colour):
        pt = (round(pt[0]*10+525), 680-round(680-(pt[1]*10+340)))
        cv2.circle(img, pt, 10, colour, -1)
        cv2.putText(img, f" {pos}", pt, cv2.FONT_HERSHEY_SIMPLEX, 1, colour, 2)

    def __getitem__(self, idx):
        frame = self.dataset[idx]
        players = frame[f"players"]
        ball = frame.get(f"ball", None)
        node_features, labels = [], []
        if self.display: 
            image = np.zeros((680, 1050, 3), dtype=np.uint8)
        # ---- Node features ----
        for p in players:
            x, y = p["coords"]  
            feats = [x/105, y/68]     # baseline: normalized coords
            node_features.append(feats)
            if self.display: self.draw_point(image, (x,y), p["position"], (255,0,0))

            role_id = ROLE_TO_IDX.get(p["position"], -1)
            labels.append(role_id)
        # ---- Ball as a node ----
        # if self.use_ball and ball is not None:
        #     bx, by = ball["coords"]
        #     node_features.append([bx/105, by/68])
        #     labels.append(-1)  # ball has no role
        #     if self.display:  self.draw_point(image, (bx, by), "ball", (0,0,255))

        if self.display:  cv2.imwrite(f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/display_graphs/img_{idx}.jpg", image)

        # ---- Build edges ----
        x = torch.tensor(node_features, dtype=torch.float)   # [N, F]
        y = torch.tensor(labels, dtype=torch.long)           # [N]
        n_nodes = x.shape[0]

        edge_index = torch.combinations(torch.arange(n_nodes), r=2).t()
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # make bidirectional

        # ---- Edge features: distances + relative coords ----
        src, dst = edge_index
        rel = (x[dst] - x[src])  # already normalized [0,1]
        dist = torch.norm(rel, dim=1, keepdim=True)  # in [0, ~1.5]
        edge_attr = torch.cat([rel, dist], dim=1)
        edge_attr = (edge_attr - edge_attr.mean(0)) / (edge_attr.std(0) + 1e-6)

        # ---- Package Data ----
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        return data








