
nombres = ["Nikkei225", "SP500", "DAX40", "FTSE250", "IPCMEX", "BTC", "ETH", "XRP", "DOGE", "USDT"]

name_to_num = {nombre: i for i, nombre in enumerate(nombres)}
num_to_name = {i: nombre for i, nombre in enumerate(nombres)}

colores = ['cyan', 'blue', 'teal', 'purple', 'royalblue', 'red', 'orangered', 'gold',  'crimson', 'darkorange']

first_approach_coint_pairs = ["DAX40 y BTC", "FTSE250 y XRP", "FTSE250 y DOGE", "DAX40 y XRP", "BTC y XRP", "SP500 y DOGE", "DAX40 y DOGE", "BTC y DOGE", "ETH y DOGE"] 

johansen_coint_pairs = ['Nikkei225 y DOGE',
 'SP500 y DAX40',
 'SP500 y DOGE',
 'DAX40 y DOGE',
 'FTSE250 y DOGE',
 'IPCMEX y DOGE',
 'BTC y ETH',
 'BTC y DOGE',
 'ETH y DOGE']