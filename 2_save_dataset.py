import pandas as pd

# Load the data
train = pd.read_csv('/home/vvhoang/ICS/AML/IEC 60870-5-104 datasets/dataset/dataset/tests_custom_120/iec104_custom_script_train_final.csv')
test = pd.read_csv('/home/vvhoang/ICS/AML/IEC 60870-5-104 datasets/dataset/dataset/tests_custom_120/iec104_custom_script_test_final.csv')

# List of columns to drop
columns_to_drop = ['flow packet APDU length min', 'flow total IEC104_I_Message_SeqIOA packets', 'fw total IEC104_I_Message_SeqIOA packets', 'bw total IEC104_I_Message_SeqIOA packets', 'fw URG flag amount', 'bw URG flag amount', 'flow SYN flag count', 'flow RST flag count', 'flow URG flag count', 'flow CWE flag count', 'flow ECE flag count', 'cot=2', 'cot=4', 'cot=5', 'cot=8', 'cot=9', 'cot=11', 'cot=12', 'cot=13', 'type_id_system_information_in_monitor_direction', 'type_id_parameter_in_control_direction', 'type_id_file_transfer']

# Drop the specified columns from train and test dataframes
train_dropped = train.drop(columns_to_drop, axis=1)
test_dropped = test.drop(columns_to_drop, axis=1)

# Save the new datasets to CSV files
train_dropped.to_csv('/home/vvhoang/ICS/AML/IEC 60870-5-104 datasets/dataset/dataset/tests_custom_120/train_dropped.csv', index=False)
test_dropped.to_csv('/home/vvhoang/ICS/AML/IEC 60870-5-104 datasets/dataset/dataset/tests_custom_120/test_dropped.csv', index=False)
