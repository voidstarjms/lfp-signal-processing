import numpy as np
from igor2 import binarywave
import matplotlib.pyplot as plt
from scipy.signal import filtfilt, butter, find_peaks

wave = binarywave.load('seizure_test_data.ibw')
w = wave['wave']

# Data
y = w['wData'] # 1D numpy array of your waveform values

fs = 10000
def butter_highpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high')
    return filtfilt(b, a, data)
cutoff = 1

end_time = 180000
y_processed = np.empty((end_time, y.shape[1]))
threshold = 0.0000165
transient_total = 0
for i in range(y.shape[1]):
    y_high_passed = butter_highpass_filter(y[:end_time, i], cutoff, fs)
    y_thresholded = np.where(np.abs(y_high_passed) < threshold, 0, y_high_passed)
    transient_total += find_peaks(y_thresholded)[0].shape[0]
    y_processed[:, i] = y_thresholded
y = y_processed
print(transient_total)

# Reconstruct x axis
header = w['wave_header']
delta  = header['sfA'][0]   # spacing between points
offset = header['sfB'][0]   # x value of first point

x = offset + delta * np.arange(len(y))

print(y.shape)    # should be (n,) for 1D
print(y.dtype)    # float32 or float64 typically
print(x[0], x[-1])  # check x range makes sense
print(w['data_units'])      # e.g. b'A' for amps, b'V' for volts
print(w['dimension_units']) # e.g. b's' for seconds

plt.plot(x, y)
plt.xlabel(w['dimension_units'].decode().strip('\x00'))
plt.ylabel(w['data_units'].decode().strip('\x00'))
plt.show()