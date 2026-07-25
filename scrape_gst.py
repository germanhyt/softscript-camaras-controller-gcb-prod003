import urllib.request, re
try:
    html = urllib.request.urlopen('https://gstreamer.freedesktop.org/data/pkg/windows/').read().decode('utf-8')
    versions = re.findall(r'href="([\d\.]+)/"', html)
    print("Available versions:", versions[-5:])
    
    if versions:
        latest = versions[-1]
        html_msvc = urllib.request.urlopen(f'https://gstreamer.freedesktop.org/data/pkg/windows/{latest}/msvc/').read().decode('utf-8')
        files = re.findall(r'href="(gstreamer-1\.0-[^"]+)"', html_msvc)
        print("Files in latest msvc:", files)
except Exception as e:
    print(e)
