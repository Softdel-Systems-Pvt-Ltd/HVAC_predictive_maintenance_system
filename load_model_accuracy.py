def load_accuracies():
    acc = {}
    try:
        with open('sensor_model_accuracy.txt') as f:
            acc['sensor_accuracy'] = float(f.read().strip())
    except Exception:
        acc['sensor_accuracy'] = None
    try:
        with open('equip_model_accuracy.txt') as f:
            acc['equip_accuracy'] = float(f.read().strip())
    except Exception:
        acc['equip_accuracy'] = None
    try:
        with open('sys_model_accuracy.txt') as f:
            acc['sys_accuracy'] = float(f.read().strip())
    except Exception:
        acc['sys_accuracy'] = None
    return acc
