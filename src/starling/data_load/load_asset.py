import pathlib

# using data from https://github.com/facebookresearch/asset

def load_asset(path, evaluation):
    result = []
    # Taking simplification 0 every time
    path_orig = path / "dataset" / ("asset."+("test" if evaluation else "valid")+".orig")
    path_simplified = path / "dataset" / ("asset."+("test" if evaluation else "valid")+".simp.0")
    with path_orig.open() as file_orig, path_simplified.open() as file_simplified:
        for line_orig, line_simplified in zip(file_orig, file_simplified):
            result.append((line_orig.strip(), line_simplified.strip()))
    tmp_list_of_n_simplifications = list()

    #This is a not so elegant way to extend the funtionality of the code above in order to get all simplifications
    #as the third element of the results triple (stf)
    for n in range(10):
        path_simplified_n = path / "dataset" / ("asset."+("test" if evaluation else "valid")+".simp."+str(n))
        with path_simplified_n.open() as file_simplified_n:
            simplifications_in_n = list()
            for l in file_simplified_n:
                l = l.rstrip()
                simplifications_in_n.append(l)
            tmp_list_of_n_simplifications.append(simplifications_in_n)
    #Transpose
    all_simplifications = [list(i) for i in zip(*tmp_list_of_n_simplifications)]
    new_data = list()
    #Add a list of all simplifications as the third element of each tuple in the result. Turns the pair structure into a tripe structure
    for i in range(len(result)):
        orig, simp = result[i]
        new_data.append((orig, simp, list(all_simplifications[i])))
    result = new_data
    return result
    