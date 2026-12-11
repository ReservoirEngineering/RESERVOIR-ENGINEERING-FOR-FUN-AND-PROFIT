#!/usr/bin/env python3
"""Assemble the single-file module from src/ into dist/<name>.html.
Usage: python3 build.py [name]   (default: unconventional)
Order of the parts is the sorted file name order under src/js/."""
import sys, glob, os
name = sys.argv[1] if len(sys.argv) > 1 else 'unconventional'
here = os.path.dirname(os.path.abspath(__file__))
r = lambda p: open(os.path.join(here, 'src', p), encoding='utf8').read()
js = ''.join(open(f, encoding='utf8').read() for f in sorted(glob.glob(os.path.join(here, 'src', 'js', '*.js'))))
out = r('head.html') + '<style>\n' + r('style.css') + '</style>\n' + r('body.html') + '<script>\n' + js + '</script>\n' + r('tail.html')
os.makedirs(os.path.join(here, 'dist'), exist_ok=True)
path = os.path.join(here, 'dist', name + '.html')
open(path, 'w', encoding='utf8').write(out)
print('wrote', path, len(out), 'bytes')
