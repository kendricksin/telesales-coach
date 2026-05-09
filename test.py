# testing audio device enumeration with pyaudio on WSL2 - run this to find the correct input_device_index for your microphone

import pyaudio  
p = pyaudio.PyAudio()
for i in range(p.get_device_count()):                                                                                                                                                               
    d = p.get_device_info_by_index(i)
    print(i, d['name'], 'in:', d['maxInputChannels'])                                                                                                                                               
p.terminate() 