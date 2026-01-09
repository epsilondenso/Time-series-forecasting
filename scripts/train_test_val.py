from keras.callbacks import EarlyStopping
from .models_tools import get_train_test_TimeSeries, get_xy_sequences 
from . import time_series as ts
from . import utils
#SEED = 42

# Semillas globales
#os.environ['PYTHONHASHSEED'] = str(SEED)
#random.seed(SEED)
#np.random.seed(SEED)
#tf.random.set_seed(SEED)

n_steps = 5
n_features = 1

total_len = len(ts.ref_time_series.data.values)
len_train = int(total_len*0.9)
len_test = total_len-len_train
len_val = len_test
len_train = len_train - len_val                                                                                                                                                           


train_time_series, val_time_series, test_time_series = get_train_test_TimeSeries(ts.precios_time_series, utils.colores)
ref_train_time_series, ref_val_time_series,  ref_test_time_series = get_train_test_TimeSeries(ts.precios_time_series, utils.colores)

for i in range(10):
  train_time_series[i].name = train_time_series[i].name[:-len("_trn")]
  test_time_series[i].name = test_time_series[i].name[:-len("_tst")]
  val_time_series[i].name = val_time_series[i].name[:-len("_val")]



train_x_sequences, train_y_sequences = get_xy_sequences(train_time_series)
val_x_sequences, val_y_sequences = get_xy_sequences(val_time_series)
test_x_sequences, test_y_sequences = get_xy_sequences(test_time_series)

early_stopping = EarlyStopping(monitor='loss', patience= 20, min_delta=0.0001, mode='min', restore_best_weights=True)

for i in range(10):
  train_time_series[i].data = train_time_series[i].data.iloc[5:]


for i in range(10):
  val_time_series[i].data = val_time_series[i].data.iloc[5:]


for i in range(10):
  test_time_series[i].data = test_time_series[i].data.iloc[5:]
