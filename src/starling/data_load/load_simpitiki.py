import pathlib
import xml.etree.ElementTree as ET


# using data from https://github.com/dhfbk/simpitiki

def load_simpitiki(path, evaluation):
    all_simps = {}
    xml_path = path / 'corpus' / 'simpitiki-v2.xml'
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for simplification in root.iter('simplification'):
        if not simplification.find('before').text or not simplification.find('after').text:
            continue
        before = simplification.find('before').text.replace('<del>', '').replace('</del>', '').replace('<ins>',
                                                                                                       '').replace(
            '</ins>', '').replace('\n\n', '\n')
        after = simplification.find('after').text.replace('<del>', '').replace('</del>', '').replace('<ins>',
                                                                                                     '').replace(
            '</ins>', '').replace('\n\n', '\n')
        if before not in all_simps:
            all_simps[before] = []
        all_simps[before].append(after)
    result = []
    for i, before in enumerate(all_simps):
        if (i % 10 == 0 and evaluation) or (i % 10 != 0 and not evaluation):
            result.append((before, all_simps[before][0], all_simps[before]))
    return result
