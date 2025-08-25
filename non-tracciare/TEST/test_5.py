window = np.hamming(len(data))
data = window*data

array_concatenato = np.empty(2*len(data), dtype=object)
array_concatenato[:len(data)] = data
array_concatenato[len(data):] = data

array_concatenato2 = np.empty(2*len(array_concatenato), dtype=object)
array_concatenato2[:len(array_concatenato)] = array_concatenato
array_concatenato2[len(array_concatenato):] = array_concatenato

data = array_concatenato2 