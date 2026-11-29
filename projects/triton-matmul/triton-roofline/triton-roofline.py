def roofline(flops: float, bytes_moved: float, peak_tflops: float, bandwidth_gbps: float) -> dict:
    """
    Returns intensity, ridge, attainable_tflops, bound and time_us for a kernel on a GPU.
    """
    intensity = flops / bytes_moved
    ridge = peak_tflops * 1000.0 / bandwidth_gbps
    a = min(peak_tflops, intensity * bandwidth_gbps / 1000.0)
    bound = "compute"
    if intensity < ridge:
        bound = "memory"
    time = flops / (a * 1000000)
    return dict(intensity=intensity, ridge=ridge, attainable_tflops=a, bound=bound, time_us=time)
