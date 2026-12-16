"""Fixed playback launcher; limits are applied in this child, never threaded preexec."""
import os,resource,sys

def _tighten(kind,ceiling):
    soft,hard=resource.getrlimit(kind)
    bounded_hard=ceiling if hard==resource.RLIM_INFINITY else min(hard,ceiling)
    bounded_soft=bounded_hard if soft==resource.RLIM_INFINITY else min(soft,bounded_hard)
    resource.setrlimit(kind,(bounded_soft,bounded_hard))


def main():
    arguments=sys.argv[1:]
    if arguments[:1]==['--gate']:
        gate=int(arguments[1])
        try:grant=os.read(gate,1)
        finally:os.close(gate)
        if grant!=b'1':return
        arguments=arguments[2:]
    seconds=int(arguments[0])
    if not 1<=seconds<=900 or arguments[1]!='/usr/bin/bwrap':raise ValueError('fixed bounded decoder required')
    _tighten(resource.RLIMIT_AS,4*1024**3)
    _tighten(resource.RLIMIT_CPU,seconds+10)
    _tighten(resource.RLIMIT_FSIZE,64*1024**2)
    _tighten(resource.RLIMIT_CORE,0)
    os.execv('/usr/bin/bwrap',arguments[1:])

if __name__=='__main__':main()
