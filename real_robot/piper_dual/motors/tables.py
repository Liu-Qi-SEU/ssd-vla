MODEL_BAUDRATE_TABLE = {
    "AGILEX-M": 1190,
    "AGILEX-S": 1191,
}

MODEL_ENCODINGS_TABLE = {}

MODEL_ENCODING_TABLE = {
    "AGILEX-M": MODEL_ENCODINGS_TABLE,
    "AGILEX-S": MODEL_ENCODINGS_TABLE,
}

MODEL_RESOLUTION_TABLE = {
    "AGILEX-M": 4096,
    "AGILEX-S": 4096,
}

MODEL_NUMBER_TABLE = {
    "AGILEX-M": 1190,
    "AGILEX-S": 1191,
}

MODEL_CONTROL_TABLE = {
    "AGILEX-M": 1190,
    "AGILEX-S": 1191,
}

# 工作起始位（直立姿势）：connect() 时臂先回到这里，方便开始遥操作/录制
INITIALIZE_POSITION = {
    "joint1": 0,
    "joint2": -100,
    "joint3": 100,
    "joint4": 0,
    "joint5": 35,
    "joint6": 0,
    "gripper": 0,
}

# 安全停靠位（2026-09 实测：此姿势下断电后臂能自行稳定躺放，无需手扶）
# disconnect() 归位到这里再断电
REST_POSITION = {
    "joint1": 0,
    "joint2": -100,
    "joint3": 100,
    "joint4": 35,
    "joint5": 2,
    "joint6": 0,
    "gripper": 0,
}
