# city_config.py

# 城市参数配置 (向后兼容)
CITY_PARAMETERS = {
    'London': {
        'FFS': 54,           # 伦敦自由流速度 (km/h)
        'truck_percent': 8   # 伦敦卡车比例 8%
    },
    'California': {
        'FFS': 54,           # 加州自由流速度 (km/h)
        'truck_percent': 10  # 加州卡车比例 10%
    },
    'NewZealand': {
        'FFS': 54,           # 新西兰自由流速度 (km/h)
        'truck_percent': 7   # 新西兰卡车比例 7%
    }
}

# 新体系：城市特定的潜力分数参数 (已精简)
CITY_PROFILES = {
    "California": {
        "w_p": 0.3,         # POI权重
        "k": 10,            # 健康因子陡峭度
        "t": 1.0,           # 健康因子阈值 (V/C)
        "truck_percent": 10, # 卡车比例
        # --- 这是恢复的关键部分 ---
        "poi_column_mapping": {
            'Commercial': 'Commercial_10km',
            'Logistics': 'Logistics_10km', 
            'Residential': 'Residential_10km',
            'Tourism': 'Tourism_10km',
            'Transit_Hub': 'Transit_Hub_10km',
            'Transport': 'Transport_10km'
        }
    },
    "London": {
        "w_p": 0.5,         # POI权重
        "k": 15,            # 健康因子陡峭度
        "t": 0.9,           # 健康因子阈值 (V/C)
        "truck_percent": 8,  # 卡车比例
        # --- 这是恢复的关键部分 ---
        "poi_column_mapping": {
            'Commercial': 'Commercial_10km',
            'Logistics': 'Logistics_10km', 
            'Residential': 'Residential_10km',
            'Tourism': 'Tourism_10km',
            'Transit_Hub': 'Transit_Hub_10km',
            'Transport': 'Transport_10km'
        }
    },
    "NewZealand": {
        "w_p": 0.4,         # POI权重
        "k": 12,            # 健康因子陡峭度
        "t": 0.95,          # 健康因子阈值 (V/C)
        "truck_percent": 7,  # 卡车比例
        # --- 这是恢复的关键部分 ---
        "poi_column_mapping": {
            'Commercial': 'Commercial_10km',
            'Logistics': 'Logistics_10km', 
            'Residential': 'Residential_10km',
            'Tourism': 'Tourism_10km',
            'Transit_Hub': 'Transit_Hub_10km',
            'Transport': 'Transport_10km'
        }
    },
}

# 简化成本参数 - POI成本=1，车道成本=POI成本的倍数
COST_PARAMS = {
    "California": {
        "poi_cost_per_unit": 1.0,      # 每个POI改造成本（标准单位）
        "lane_cost_multiplier": 20.0,   # 车道成本是POI成本的20倍
        "historical_avg_poi_changes": 67041.50,  # 历史平均年POI变化数（4年对比）
    },
    "London": {
        "poi_cost_per_unit": 1.0,      # 每个POI改造成本（标准单位）
        "lane_cost_multiplier": 14.0,   # 车道成本是POI成本的14倍
        "historical_avg_poi_changes": 50290.75,  # 历史平均年POI变化数（8年对比）
    },
    "NewZealand": {
        "poi_cost_per_unit": 1.0,      # 每个POI改造成本（标准单位）
        "lane_cost_multiplier": 12.0,   # 车道成本是POI成本的12倍
        "historical_avg_poi_changes": 34644.75,  # 历史平均年POI变化数（8年对比）
    },
}

# 服务量表数据 - Rural Area Type
_BASE_SERVICE_VOLUME_THRESHOLDS = {
    (0, 10): {"B": 46100, "C": 62000, "D": 74800, "E": 84700},
    (10, 20): {"B": 43900, "C": 59000, "D": 71200, "E": 80700},
    (20, 30): {"B": 41900, "C": 56300, "D": 68000, "E": 77000},
    (30, 100): {"B": 40100, "C": 53900, "D": 65000, "E": 73700},
}

_SERVICE_LANE_COUNTS = [2, 4, 6, 8, 10, 12]


def _scale_thresholds(base: dict, multiplier: float) -> dict:
    return {level: int(round(value * multiplier)) for level, value in base.items()}


SERVICE_VOLUME_TABLE = {
    lanes: {
        truck_range: _scale_thresholds(base_thresholds, lanes / 4.0)
        for truck_range, base_thresholds in _BASE_SERVICE_VOLUME_THRESHOLDS.items()
    }
    for lanes in _SERVICE_LANE_COUNTS
}
