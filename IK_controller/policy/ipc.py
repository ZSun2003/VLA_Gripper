import pickle
import struct


def receive(stream):
    header = stream.read(8)
    if len(header) != 8:
        return None
    length = struct.unpack(">Q", header)[0]
    if length > 64 * 1024 * 1024:
        raise ValueError("策略进程消息过大")
    payload = stream.read(length)
    if len(payload) != length:
        return None
    return pickle.loads(payload)


def send(stream, value):
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack(">Q", len(payload)))
    stream.write(payload)
    stream.flush()
