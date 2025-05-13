import subprocess

cmd = ['python', 't.py', '-c', 'configs/basic.yaml']
process = subprocess.Popen(cmd)
process.wait()  # Wait for the process to complete

cmd = ['python', 't.py', '-c', 'configs/narrow.yaml']
process = subprocess.Popen(cmd)
process.wait()  # Wait for the process to complete
