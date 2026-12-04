# memsample.py OUT.tsv  -> every 1 s: epoch, system used GB (active+wired+compressed), swap used GB
import subprocess, time, sys, re
out=open(sys.argv[1],'a')
while True:
    v=subprocess.run(['vm_stat'],capture_output=True,text=True).stdout
    ps=int(re.search(r'page size of (\d+)',v).group(1))
    g=lambda k: int(re.search(k+r':\s+(\d+)',v).group(1))
    used=(g('Pages active')+g('Pages wired down')+g('Pages occupied by compressor'))*ps/1e9
    sw=subprocess.run(['sysctl','-n','vm.swapusage'],capture_output=True,text=True).stdout
    m=re.search(r'used = ([\d.]+)M',sw); swap=float(m.group(1))/1024 if m else 0
    out.write(f"{time.time():.0f}\t{used:.1f}\t{swap:.2f}\n"); out.flush(); time.sleep(1)
