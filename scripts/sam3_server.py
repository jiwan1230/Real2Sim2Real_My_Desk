"""SAM3 for the real robot PC: perception.serve_sam3 on the workstation's 127.0.0.1:PORT, reached from the laptop
through an SSH tunnel (perception.Sam3Client(("127.0.0.1", PORT), AUTHKEY)).

    cd ~/real2sim/desk_sim/scripts && CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 ../../.venv-skill/bin/python sam3_server.py
    ssh -N -L 47123:127.0.0.1:47123 airslab                      # on the laptop
"""
import multiprocessing as mp
import os

import perception as pc

PORT, AUTHKEY = 47123, os.environ["REAL2SIM_SAM_KEY"].encode()   # any shared secret, same on both machines

if __name__ == "__main__":
    ready = mp.Event()
    print(f"SAM3 server on 127.0.0.1:{PORT}", flush=True)
    pc.serve_sam3(("127.0.0.1", PORT), AUTHKEY, ready)
