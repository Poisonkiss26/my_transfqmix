# import sys
# sys.path.append('..')
# from ..config.config import max_seq_length
class Config:
    PRODUCTION_RATES = [2, 4, 6, 8, 10]
    POWER_LIST = [6., 12., 18., 24., 30.]
    UNIT_ENERGY_COST = 1.0
    STORAGE_CAPACITY = 100
    INIT_STORAGE = 0

    PRODUCTION_UNIT_TIME = 5
    STATE_TRANSITION_TIME = 5
    DECISION_INTERVAL = 15

    N_STEPS = 500
    sc_factor = 0.01
    FACTORY_1 = {
        "warehouses": {
            "in_warehouse_1": {},
            "export_warehouse_1": {"init_storage": 0, "storage_capacity": STORAGE_CAPACITY},
        },

        "machines": {
            "machine_1": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
        },

        "products": {
            "product_1": {"material_costs_per_unit": [1], "material_price_per_unit": [5.], "production_line": (["in_warehouse_1"], "machine_1", ["export_warehouse_1"])},
        },

    }

    FACTORY_2 = {
        "warehouses": {
            "import_warehouse_1": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "in_warehouse_2": {},
            "out_warehouse_2": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "export_warehouse_2": {"init_storage": 0, "storage_capacity": STORAGE_CAPACITY},
            "export_warehouse_1-2": {"init_storage": 0, "storage_capacity": STORAGE_CAPACITY},
        },

        "machines": {
            "machine_2": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
            "machine_1-2": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
        },

        "products": {
            "product_2": {"material_costs_per_unit": [1], "material_price_per_unit": [10.], "production_line": (["in_warehouse_2"], "machine_2", ["out_warehouse_2", "export_warehouse_2"])},
            "product_1-2": {"material_costs_per_unit": [2, 1], "material_price_per_unit": [0., 0.], "production_line": (["import_warehouse_1", "out_warehouse_2"], "machine_1-2", ["export_warehouse_1-2"])},
        },
        
    }

    FACTORY_3 = {
        "warehouses": {
            "in_warehouse_3":{},
            "out_warehouse_3a": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "out_warehouse_3b": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "import_warehouse_1-2": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "import_warehouse_2": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "export_warehouse_2-3": {"init_storage": 0, "storage_capacity": STORAGE_CAPACITY},
            "out_warehouse_1-2-3": {"init_storage": 0},
        },

        "machines": {
            "machine_3": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
            "machine_1-2-3": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
            "machine_2-3": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
        },

        "products": {
            "product_3": {"material_costs_per_unit": [1], "material_price_per_unit": [15.], "production_line": (["in_warehouse_3"], "machine_3", ["out_warehouse_3a", "out_warehouse_3b"])},
            "product_1-2-3": {"material_costs_per_unit": [2, 1], "material_price_per_unit": [0., 0.], "production_line": (["import_warehouse_1-2", "out_warehouse_3a"], "machine_1-2-3", ["out_warehouse_1-2-3"])},
            "product_2-3": {"material_costs_per_unit": [1, 2], "material_price_per_unit": [0., 0.], "production_line": (["import_warehouse_2", "out_warehouse_3b"], "machine_2-3", ["export_warehouse_2-3"])},
        },
        
    }

    FACTORY_4 = {
        "warehouses": {
            "in_warehouse_4": {},
            "out_warehouse_4": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "import_warehouse_2-3": {"init_storage": INIT_STORAGE, "storage_capacity": STORAGE_CAPACITY},
            "out_warehouse_2-3-4": {"init_storage": 0},
        },

        "machines": {
            "machine_4": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
            "machine_2-3-4": {"production_rates": PRODUCTION_RATES, "power_list": POWER_LIST},
        },

        "products": {
            "product_4": {"material_costs_per_unit": [1], "material_price_per_unit": [20.], "production_line": (["in_warehouse_4"], "machine_4", ["out_warehouse_4"])},
            "product_2-3-4": {"material_costs_per_unit": [1, 4], "material_price_per_unit": [0., 0.], "production_line": (["import_warehouse_2-3", "out_warehouse_4"], "machine_2-3-4", ["out_warehouse_2-3-4"])},
        },

    }

    LORRIES = {
            "lorry_1": {"capacity": 80, "min_load": 40, "average_delay": 25, "route": (["factory_1", "export_warehouse_1"], ["factory_2", "import_warehouse_1"])},
            "lorry_2": {"capacity": 80, "min_load": 40, "average_delay": 25, "route": (["factory_2", "export_warehouse_2"], ["factory_3", "import_warehouse_2"])},
            "lorry_1-2": {"capacity": 40, "min_load": 20, "average_delay": 25, "route": (["factory_2", "export_warehouse_1-2"], ["factory_3", "import_warehouse_1-2"])},
            "lorry_2-3": {"capacity": 40, "min_load": 20, "average_delay": 25, "route": (["factory_3", "export_warehouse_2-3"], ["factory_4", "import_warehouse_2-3"])},
        }

    WAREHOUSES_UNDER_MONITOR = {
        "factory_1": ["export_warehouse_1"],
        "factory_2": ["import_warehouse_1", "out_warehouse_2", "export_warehouse_2", "export_warehouse_1-2"],
        "factory_3": ["out_warehouse_3a", "out_warehouse_3b", "import_warehouse_1-2", "import_warehouse_2", "export_warehouse_2-3", "out_warehouse_1-2-3"],
        "factory_4": ["out_warehouse_4", "import_warehouse_2-3", "out_warehouse_2-3-4"]
    }

    WAREHOUSES_LIST = ["export_warehouse_1", 
                        "import_warehouse_1", "out_warehouse_2", "export_warehouse_2", "export_warehouse_1-2", 
                        "out_warehouse_3a", "out_warehouse_3b", "import_warehouse_1-2", "import_warehouse_2", "export_warehouse_2-3", "out_warehouse_1-2-3", 
                        "out_warehouse_4", "import_warehouse_2-3", "out_warehouse_2-3-4"]

    VOLUME_COEFF = [1, 
                    1, 1, 1, 3, 
                    1, 1, 3, 1, 3, 0, 
                    1, 3, 0]
    
    ENERGY_COST_COEFF = {"machine_1": 0.25, 

                        "machine_2": 0.25, 
                        "machine_1-2": 1.0, 
                        
                        "machine_3": 0.25, 
                        "machine_1-2-3": 1.0, 
                        "machine_2-3": 1.0, 
                        
                        "machine_4": 0.25, 
                        "machine_2-3-4": 1.0}

    OBSERVATION_WAREHOUSE = {
        "machine_1": ["export_warehouse_1", "import_warehouse_1"],

        "machine_2": ["import_warehouse_1", "out_warehouse_2", "export_warehouse_2", "export_warehouse_1-2", "import_warehouse_2"],
        "machine_1-2": ["import_warehouse_1", "out_warehouse_2", "export_warehouse_2", "export_warehouse_1-2", "import_warehouse_1-2"],

        "machine_3": ["out_warehouse_3a", "out_warehouse_3b", "import_warehouse_1-2", "import_warehouse_2", "export_warehouse_2-3"],
        "machine_1-2-3": ["out_warehouse_3a", "out_warehouse_3b", "import_warehouse_1-2"],
        "machine_2-3": ["out_warehouse_3a", "out_warehouse_3b", "import_warehouse_2", "export_warehouse_2-3", "import_warehouse_2-3"],

        "machine_4": ["out_warehouse_4", "import_warehouse_2-3"],
        "machine_2-3-4": ["out_warehouse_4", "import_warehouse_2-3"],
    }

    OBSERVATION_LORRY = {
        "machine_1": ["lorry_1"],

        "machine_2": ["lorry_1", "lorry_2"],
        "machine_1-2": ["lorry_1", "lorry_1-2"],

        "machine_3": ["lorry_2", "lorry_1-2"],
        "machine_1-2-3": ["lorry_1-2"],
        "machine_2-3": ["lorry_2", "lorry_2-3"],

        "machine_4": ["lorry_2-3"],
        "machine_2-3-4": ["lorry_2-3"],

    }

    REWARD_INFO = {
        "target_warehouses": ["out_warehouse_1-2-3", "out_warehouse_2-3-4"],
        "prices": [100., 200.],
    }

    ENTITY_NAMES = WAREHOUSES_LIST + list(LORRIES.keys())
    IND = list(range(len(ENTITY_NAMES)))
    ENTITY_INDEX = {k:v for k,v in zip(ENTITY_NAMES, IND)}

    OBSERVED_ENTITY_NUMBER = {
        0:3,
        1:7,
        2:7,
        3:7,
        4:4,
        5:7,
        6:3,
        7:3,
    }
    OBSERVED_WH_NUMBER = {
        0: 2,
        1: 5,
        2: 5,
        3: 5,
        4: 3,
        5: 5,
        6: 2,
        7: 2,
    }
    OBSERVED_LORRY_NUMBER = {
        0: 1,
        1: 2,
        2: 2,
        3: 2,
        4: 1,
        5: 2,
        6: 1,
        7: 1,
    }

    MACHINE_TOPOLOGY_ENCODING = {
    # machine_1: 最上游，单原料入口，经lorry到factory_2
    "machine_1": [1.00, 1,0,0 , 1,0 , 1.0],   # 距离=3/3, 上游=0, 下游=1, 跨厂瓶颈
    
    # machine_2: factory_2起点，双出口（本地out_2 + 出口export_2）
    "machine_2": [0.67, 1,0,0 , 0,1 , 1.0],   # 距离=2/3, 下游分支多
    
    # machine_1-2: 合并点（import_1 + out_2），出口到factory_3
    "machine_1-2": [0.33, 0,0,1, 1,0 , 1.0], # 距离=1/3, 上游=2, 跨厂瓶颈
    
    # machine_3: factory_3起点，双出口分流（3a和3b）
    "machine_3": [0.33, 1,0,0 , 0,1 , 0.0],   # 距离=1/3, 下游分支多
    
    # machine_1-2-3: 合并点（import_1-2 + out_3a），最终产品
    "machine_1-2-3": [0.00, 0,0,1 , 1,0 , 0.0], # 距离=0, 上游=2, 终点
    
    # machine_2-3: 合并点（import_2 + out_3b），出口到factory_4
    "machine_2-3": [0.33, 0,0,1 , 1,0 , 1.0],   # 距离=1/3, 上游=2, 跨厂瓶颈
    
    # machine_4: factory_4起点，单出口到本地合并点
    "machine_4": [0.33, 1,0,0 , 1,0 , 0.0],     # 距离=1/3
    
    # machine_2-3-4: 合并点（import_2-3 + out_4），最终产品
    "machine_2-3-4": [0.00, 0,0,1 , 1,0 , 0.0], # 距离=0, 上游=2, 终点
}

    TOPOLOGY_ENCODING = { # 第一维是到最终产品经过的machine数量/3，第二维是下游是否有machine，第三维是是否是跨工厂转运点
        # Factory 1
        "export_warehouse_1":   [0.67, 0.0, 1],  # 下游: 无（连lorry）
        
        # Factory 2  
        "import_warehouse_1":   [0.67, 1.0, 1],  # 下游: machine_1-2
        "out_warehouse_2":      [0.67, 1.0, 0.0],  # 下游: machine_1-2（注意不是2，是1-2用它）
        "export_warehouse_2":   [0.67, 0.0, 1],  # 下游: 无
        "export_warehouse_1-2": [0.33, 0.0, 1],  # 下游: 无
        
        # Factory 3
        "out_warehouse_3a":     [0.33, 1.0, 0.0],  # 下游: machine_1-2-3
        "out_warehouse_3b":     [0.67, 1.0, 0.0],  # 下游: machine_1-2-3 + machine_2-3（2个！）
        "import_warehouse_1-2": [0.33, 1.0, 1],  # 下游: machine_1-2-3
        "import_warehouse_2":   [0.67, 1.0, 1],  # 下游: machine_2-3
        "export_warehouse_2-3": [0.33, 0.0, 1],  # 下游: 无
        "out_warehouse_1-2-3":  [0, 0, 0],
        
        # Factory 4
        "out_warehouse_4":      [0.33, 1.0, 0.0],  # 下游: machine_2-3-4
        "import_warehouse_2-3": [0.33, 1.0, 1],  # 下游: machine_2-3-4
        "out_warehouse_2-3-4" : [0, 0, 0],
        "lorry_1": [0.67],    # factory_1 -> factory_2, 原料线
        "lorry_2": [0.67],    # factory_2 -> factory_3, 中间转运
        "lorry_1-2": [0.33],  # factory_2 -> factory_3, 合并后转运
        "lorry_2-3": [0.33],  # factory_3 -> factory_4, 接近最终产品
    }

    # Lorry拓扑编码: [到终点的距离, 起点类型, 终点类型, 运输角色]
    # 起点/终点类型: 0=原料入口, 1=中间仓库, 2=最终产品
    # 运输角色: 0=原料供给线, 1=中间转运, 2=最终配送
