
POSITIONS = ["GK","CB", "LCB", "RCB",  "LWB", "RWB","LM", "RM","CM", "AM","LW", "RW","CF", "LF", "RF","SUB"]
ROLE_TO_IDX = {pos: i for i, pos in enumerate(POSITIONS)}
IDX_TO_ROLE = {i: pos for pos, i in ROLE_TO_IDX.items()}
