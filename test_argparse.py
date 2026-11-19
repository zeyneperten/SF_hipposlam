import argparse
p = argparse.ArgumentParser()
p.add_argument('--depth_sensor', type=bool, default=False)
args = p.parse_args(['--depth_sensor=False'])
print(f"When passing '--depth_sensor=False', args.depth_sensor is: {args.depth_sensor} (Type: {type(args.depth_sensor).__name__})")
