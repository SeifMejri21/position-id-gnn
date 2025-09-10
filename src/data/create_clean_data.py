import sys
sys.path.append("C:/Users/Administrator/PycharmProjects/position-id-gnn")

from src.utils.helpers import read_json, save_json

matches = read_json("C:/Users/Administrator/PycharmProjects/position-id-gnn/data/matches.json")



positions_list = []
positions_names_list = []

for match in matches:
    clan_players_dict = {}
    clan_tracking_data = {}
    match_data = read_json(f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/matches/{match['id']}/match_data.json")
    tracking_data = read_json(f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/matches/{match['id']}/structured_data.json")

    teams_dict = {match_data['home_team']['id']: {'name': match_data['home_team']['name'], 'type': 'home'},
                  match_data['away_team']['id']: {'name': match_data['away_team']['name'], 'type': 'away'}}
    for pl in match_data['players']:
        positions_list.append(pl['player_role']['acronym'])
        positions_names_list.append(pl['player_role']['name'])
        clan_players_dict[pl['trackable_object']] = {"name": f"{pl['first_name']} {pl['last_name']}",
                                                     "position": pl['player_role']['acronym'], "position_name": pl['player_role']['name'],
                                                     "number": pl['number'], "team_id": pl['team_id'], "player_id": pl['id']}
 
    ball = match_data['ball']
    clan_tracking_data = {"teams": teams_dict, "tracking_data": tracking_data, "players": clan_players_dict, 'ball':  ball}
    save_json(clan_tracking_data, f"C:/Users/Administrator/PycharmProjects/position-id-gnn/data/matches/{match['id']}/clean_tracking_data.json")
    # break



positions_list = list(set(positions_list))
positions_names_list = list(set(positions_names_list))
