import simpy
import random
import statistics
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

RANDOM_SEED = 42

class Config:
    d_edge = 10.0
    d_cloud = 80.0
    d_edge_cloud = 70.0
    proc_edge_mean = 20.0
    proc_cloud_mean = 50.0
    devices = 50
    arrival_rate_per_device = 0.05
    f_forward = 0.3
    edge_capacity = 4
    cloud_capacity = 16
    edge_queue = None
    cloud_queue = None
    sim_time = 1000

class Task:
    def __init__(self, id, created_at):
        self.id = id
        self.created_at = created_at
        self.timestamps = {}

    def mark(self, key, t):
        self.timestamps[key] = t

    def latency_ms(self):
        end = self.timestamps.get('end', None)
        if end is None:
            end = self.timestamps.get('sent_back',
                  self.timestamps.get('processed_at',
                  self.timestamps.get('arrival_cloud', self.created_at)))
        return (end - self.created_at) * 1000.0

def device_process(env, device_id, cfg, results, mode):
    i = 0
    while True:
        lam = cfg.arrival_rate_per_device
        if lam <= 0:
            break
        inter = random.expovariate(lam)
        yield env.timeout(inter)
        i += 1
        t = Task(f"dev{device_id}-{i}", env.now)
        t.mark('created', env.now)
        if mode == 'cloud_only':
            yield env.timeout(cfg.d_cloud / 1000.0)
            t.mark('arrival_cloud', env.now)
            env.process(cloud_server(env, t, cfg, results))
        else:
            yield env.timeout(cfg.d_edge / 1000.0)
            t.mark('arrival_edge', env.now)
            env.process(edge_server(env, t, cfg, results))

def edge_server(env, task, cfg, results):
    with edge_resource.request() as req:
        yield req
        task.mark('edge_service_start', env.now)
        proc = random.expovariate(1.0 / cfg.proc_edge_mean)
        yield env.timeout(proc / 1000.0)
        task.mark('edge_service_end', env.now)

        if random.random() < cfg.f_forward:
            yield env.timeout(cfg.d_edge_cloud / 1000.0)
            task.mark('arrival_cloud', env.now)
            env.process(cloud_server(env, task, cfg, results))
        else:
            yield env.timeout(cfg.d_edge / 1000.0)
            task.mark('sent_back', env.now)
            task.mark('end', env.now)
            results.append(task)

def cloud_server(env, task, cfg, results):
    with cloud_resource.request() as req:
        yield req
        task.mark('cloud_service_start', env.now)
        proc = random.expovariate(1.0 / cfg.proc_cloud_mean)
        yield env.timeout(proc / 1000.0)
        task.mark('cloud_service_end', env.now)

        if 'arrival_edge' in task.timestamps:
            yield env.timeout(cfg.d_edge_cloud / 1000.0)
            yield env.timeout(cfg.d_edge / 1000.0)
        else:
            yield env.timeout(cfg.d_cloud / 1000.0)

        task.mark('end', env.now)
        results.append(task)

def run_simulation(cfg, mode='cloud_only', seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    env = simpy.Environment()

    global edge_resource, cloud_resource
    edge_resource = simpy.Resource(env, capacity=cfg.edge_capacity)
    cloud_resource = simpy.Resource(env, capacity=cfg.cloud_capacity)

    results = []
    for d in range(cfg.devices):
        env.process(device_process(env, d, cfg, results, mode))

    env.run(until=cfg.sim_time)

    latencies = [t.latency_ms() for t in results if 'end' in t.timestamps]
    df = pd.DataFrame({
        'task_id': [t.id for t in results if 'end' in t.timestamps],
        'latency_ms': latencies,
        'created_s': [t.created_at for t in results if 'end' in t.timestamps]
    })
    return df

def summarize_df(df):
    if df.empty:
        return {}
    arr = df['latency_ms'].values
    s = {
        'count': len(arr),
        'mean': float(np.mean(arr)),
        'median': float(np.percentile(arr,50)),
        'p90': float(np.percentile(arr,90)),
        'p99': float(np.percentile(arr,99)),
        'std': float(np.std(arr))
    }
    return s

def plot_cdfs(df_cloud, df_fog, out_prefix='latency'):
    plt.figure()
    for df, label in [(df_cloud, 'Cloud-only'), (df_fog, 'Fog-assisted')]:
        if df is None or df.empty:
            continue
        x = np.sort(df['latency_ms'].values)
        y = np.arange(1, len(x)+1) / len(x)
        plt.plot(x, y, label=label)
    plt.xlabel('Latency (ms)')
    plt.ylabel('CDF')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_prefix + '_cdf.png')
    plt.close()

def bar_stats(stat_cloud, stat_fog, out_prefix='stats'):
    keys = ['mean','median','p90','p99']
    cloud_vals = [stat_cloud.get(k, math.nan) for k in keys]
    fog_vals = [stat_fog.get(k, math.nan) for k in keys]
    x = np.arange(len(keys))
    width = 0.35
    plt.figure()
    plt.bar(x-width/2, cloud_vals, width)
    plt.bar(x+width/2, fog_vals, width)
    plt.xticks(x, keys)
    plt.ylabel('Latency (ms)')
    plt.legend(['Cloud-only','Fog-assisted'])
    plt.tight_layout()
    plt.savefig(out_prefix + '_bars.png')
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['cloud_only','fog_assisted'], default='cloud_only')
    parser.add_argument('--sim-time', type=float, default=Config.sim_time)
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    cfg = Config()
    cfg.sim_time = args.sim_time

    df = run_simulation(cfg, mode=args.mode, seed=args.seed)
    stats = summarize_df(df)
    print(f"Mode: {args.mode} | Tasks completed: {stats.get('count',0)}")
    print(stats)

    df.to_csv(f"results_{args.mode}.csv", index=False)

    try:
        other_mode = 'fog_assisted' if args.mode=='cloud_only' else 'cloud_only'
        import os
        if os.path.exists(f"results_{other_mode}.csv"):
            df_other = pd.read_csv(f"results_{other_mode}.csv")
            if args.mode == 'cloud_only':
                df_cloud = df
                df_fog = df_other
            else:
                df_fog = df
                df_cloud = df_other
            stat_cloud = summarize_df(df_cloud)
            stat_fog = summarize_df(df_fog)
            print('\nComparison:')
            print('Cloud-only stats:', stat_cloud)
            print('Fog-assisted stats:', stat_fog)
            plot_cdfs(df_cloud, df_fog)
            bar_stats(stat_cloud, stat_fog)
            print('Plots saved: latency_cdf.png, stats_bars.png')
    except Exception as e:
        print('Could not produce comparison plots:', e)
