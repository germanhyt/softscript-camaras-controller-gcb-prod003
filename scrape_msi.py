import urllib.request, re
try:
    html = urllib.request.urlopen('https://gstreamer.freedesktop.org/data/pkg/windows/').read().decode('utf-8')
    versions = re.findall(r'href="([\d\.]+)/"', html)
    print("Versions:", versions[-10:])
    for v in reversed(versions):
        try:
            msvc_html = urllib.request.urlopen(f'https://gstreamer.freedesktop.org/data/pkg/windows/{v}/msvc/').read().decode('utf-8')
            msis = re.findall(r'href="(gstreamer-1\.0-[^"]+\.msi)"', msvc_html)
            if msis:
                print(f"Found MSIs in {v}:", msis)
                break
        except:
            pass
except Exception as e:
    print(e)
