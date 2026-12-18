# Build a GP conditioned only on scalar objective values.
function build_gp(X, values, length_scales, signal_variance, function_noise)
    kernel = ARDRBFKernel(length_scales, signal_variance)
    return build_rbf_gp(X, values, kernel; function_noise=function_noise)
end
