import os
import sys
import time
import argparse
import threading

def cpu_heavy_loop():
    """
    Runs a tight loop to consume CPU. In Python, due to the GIL,
    a single thread doing pure math will consume 100% of one core.
    """
    while True:
        # Perform basic arithmetic to keep the CPU thread busy
        _ = 12345 * 54321

def main():
    parser = argparse.ArgumentParser(description="Generate artificial CPU and RAM load in a single process to test the anomaly detector.")
    parser.add_argument("--cpu-cores", type=int, default=1, help="Number of CPU threads to spin up. Note: due to Python's GIL, 1 or more threads will fully saturate 1 core (100% CPU). (default: 1)")
    parser.add_argument("--ram-mb", type=int, default=800, help="Amount of RAM to consume in MB (default: 800)")
    args = parser.parse_args()

    pid = os.getpid()
    print("=" * 60)
    print(" PROCESS ANOMALY DETECTOR - STRESS TEST UTILITY")
    print("=" * 60)
    print(f"Process Name : python.exe")
    print(f"Process PID  : {pid}")
    print(f"Target RAM   : {args.ram_mb} MB")
    print(f"Target CPU   : Saturation via {args.cpu_cores} thread(s)")
    print("=" * 60)
    print("Allocating memory...")

    # Allocate RAM (using a list of byte arrays, ~1MB each)
    dummy_data = []
    try:
        for _ in range(args.ram_mb):
            # 1 MB of bytes
            dummy_data.append(bytearray(1024 * 1024))
        print(f"Successfully allocated ~{args.ram_mb} MB of memory.")
    except MemoryError:
        print("Error: Out of memory during allocation. Try a lower --ram-mb value.")
        sys.exit(1)

    print("\nSpawning CPU threads...")
    threads = []
    # Start threads to load the CPU inside the same process
    for i in range(args.cpu_cores):
        t = threading.Thread(target=cpu_heavy_loop, daemon=True)
        t.start()
        threads.append(t)
        print(f" -> Started CPU thread {i+1}")

    print("\n" + "#" * 60)
    print(" STRESS TEST RUNNING")
    print(f"Look for PID {pid} (python.exe) in your Streamlit Anomaly Dashboard!")
    print(f"It should show ~100% CPU and ~{args.ram_mb}MB RAM.")
    print("Press Enter to stop the test and release resources.")
    print("#" * 60)

    try:
        input()
    except KeyboardInterrupt:
        pass
    finally:
        print("\nCleaning up resources...")
        # Since threads are daemon, they will exit when the main thread terminates.
        # Clearing dummy_data references to free memory
        dummy_data.clear()
        print("Memory freed. Exiting cleanly.")

if __name__ == "__main__":
    main()
