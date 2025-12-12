module my_glmnet

using LinearAlgebra, Statistics, Random
using Printf

struct GLMNetPath
    lambda::Vector{Float64}
    beta::Matrix{Float64}
    intercept::Vector{Float64}
    df::Vector{Int}
    pct_dev::Vector{Float64}
end

abstract type GLMFamily end
struct Normal<: GLMFamily end
struct Binomial<: GLMFamily end

#regularization paths calculated with coordinate descent
soft_threshold(z, gamma) = sign(z) * max(abs(z) - gamma, 0.0)
sigmoid(z) = 1 ./ (1 .+ exp.(-z))

function coord_desc_normal(b_old, r, x, y, beta, alpha, lambda; tol=1e-6, maxiter=1000)
    n, p = size(x)

    for iter in 1:maxiter
        copyto!(b_old, beta)
        for j in 1:p
            #uses warm starts
            mul!(r, x, beta)
            xj = @view x[:, j]
            @. r = y - r + @view(x[:, j]) * beta[j]
            zj = dot(xj, r) / n
            beta[j] = soft_threshold(zj, lambda * alpha) / (1 + lambda * (1 - alpha))
        end

        diff = 0.0
        @simd for j in 1:p
            d = beta[j] - b_old[j]
            diff += d^2
        end
        if diff < tol^2
            break
        end
    end

    return beta
end

function calc_lambdas(x::AbstractMatrix, y::AbstractVector; k=100, min_ratio=1e-4)
    n, p = size(x)
    maxval = 0.0
    for j in 1:p
        v = abs(dot(@view(x[:, j]), y))
        if v > maxval
            maxval = v
        end
    end
    lambdas = zeros(k)
    lmax = log(maxval / n)
    lmin = log(maxval / n * min_ratio)
    step = (lmin - lmax) / (k - 1)
    for i in 1:k
        lambdas[i] = exp(lmax + (i - 1) * step)
    end
    return lambdas
end

function glm_path(x::AbstractMatrix, y::AbstractVector; alpha=1.0, k=100, stopearly::Bool=true, min_diff::Real=1e-5, max_dev::Real=0.999)
    n, p = size(x)
    ux = mean(x, dims=1)
    sigx = std(x, dims=1)
    xs = (x .- ux) ./ sigx
    ys = y .- mean(y)
    lambdas = calc_lambdas(xs, ys; k=k)

    beta = zeros(p, k)
    intercepts = zeros(k)
    df = zeros(Int, k)
    pct_dev = zeros(k)
    beta_vec = zeros(p)
    b_old = zeros(p)
    r = zeros(n)
    yfit = zeros(n)
    TSS = sum((ys).^2)
    last_ratio = Inf
    l_count = 0
    i = 1

    while i <= k
        lambda = lambdas[i]
        coord_desc_normal(b_old, r, xs, ys, beta_vec, alpha, lambda)
        
        @simd for j in 1:p
            beta[j,i] = beta_vec[j] / sigx[j]
        end
        for j in 1:p
            intercepts[i] += ux[j] * beta[j,i]
        end
        intercepts[i] = mean(y) - intercepts[i]
        for j in 1:p
            df[i] += (beta[j,i] != 0)
        end

        for t in 1:n
            yfit[t] = intercepts[i]
            @simd for j in 1:p
                yfit[t] += x[t,j] * beta[j,i]
            end
        end
        rss = 0.0
        @simd for t in 1:n
            rss += (y[t] - yfit[t]) ^ 2
        end
        dev_ratio = rss / max(TSS, eps(eltype(rss)))
        pct_dev[i] = 1 - rss / TSS
        l_count += 1
        if stopearly
            if last_ratio - dev_ratio < min_diff || pct_dev[i] > max_dev
                if l_count < k
                    lambdas = lambdas[1:l_count]
                    beta = beta[:, 1:l_count]
                    intercepts = intercepts[1:l_count]
                    df = df[1:l_count]
                    pct_dev = pct_dev[1:l_count]
                end
                break
            end
        end
        last_ratio = dev_ratio
        i += 1
    end
    return GLMNetPath(lambdas, beta, intercepts, df, pct_dev)
end

function Base.show(io::IO, path::GLMNetPath)
    k = length(path.lambda)
    println(io, "Least Squares GLMNet Solution Paths:")
    println(io, "──────────────────────────────────────────────")
    println(io, "        df    pct_dev        λ")
    println(io, "──────────────────────────────────────────────")

    for i in 1:k
        @printf(io, "[%3d]   %2d    %.6f    %.6f\n",
            i, path.df[i], path.pct_dev[i], path.lambda[i])
    end
end

#k-fold cross-validation
struct CrossVal
    path::GLMNetPath
    nfolds::Int
    lambda::Vector{Float64}
    mean_error::Vector{Float64}
    std_error::Vector{Float64}
    lambda_min::Float64
    lambda_1se::Float64
end

function kfolds(n, k)
    split = shuffle(1:n)
    folds = [split[floor(Int,(i-1)*n/k)+1 : floor(Int,i*n/k)] for i in 1:k]
    return folds
end

function cross_validate(x::AbstractMatrix, y::AbstractVector; k=10, alpha=1.0)
    n, p = size(x)
    path = glm_path(x, y; alpha=alpha, stopearly = true)
    lambdas = path.lambda
    l = length(lambdas)
    errors = zeros(l, k)
    folds = kfolds(n, k)
    for (K, test) in enumerate(folds)
        train = setdiff(1:n, test)
        xtrain = @view x[train, :]
        ytrain = @view y[train]
        xtest = @view x[test, :]
        ytest = @view y[test]
        ypred = zeros(length(test))

        train_path = glm_path(xtrain, ytrain; alpha=alpha, k=l, stopearly=false)
        for i in 1:l
            tmp_beta = @view train_path.beta[:,i]
            b0 = train_path.intercept[i]
            mul!(ypred, xtest, tmp_beta)
            ypred .+= b0 
            @. ypred = (ytest - ypred) ^ 2
            
            errors[i, K] = mean(ypred)
        end
    end
    #find min and 1se from min lambdas
    me = mean(errors, dims=2)[:]
    stde = std(errors, dims=2)[:] ./ sqrt(k)
    minid = argmin(me)
    lmin = lambdas[minid]
    stde_range = me[minid] + stde[minid]
    id1se = findlast(me .<= stde_range)
    l1se = lambdas[id1se]
    return CrossVal(path, k, lambdas, me, stde, lmin, l1se)
end

function Base.show(io::IO, cv::CrossVal)
    path = cv.path
    i = findfirst(cv.lambda .== cv.lambda_min)
    println(io,"best λ in $(cv.nfolds) folds: $(cv.lambda_min)")
    @printf io "Mean Loss: %.3f, Std Error: %.3f \n" cv.mean_error[i] cv.std_error[i]
    println(io,"1 Standard Error rule: $(cv.lambda_1se)")
end

function best_coef(cv::CrossVal; lambda_choice=:min)
    lc = lambda_choice == :min ? cv.lambda_min : cv.lambda_1se
    id = findfirst(cv.lambda .≈ lc)
    return cv.path.beta[:, id]
end

#create fitted model
struct FittedModel
    beta::Vector{Float64}
    intercept::Float64
    lambda::Float64
end

function fit(cv::CrossVal; lambda_choice=:min) 
    lc = lambda_choice == :min ? cv.lambda_min : cv.lambda_1se
    id = findfirst(cv.lambda .≈ lc)
    beta = cv.path.beta[:, id]
    b0 = cv.path.intercept[id]
    return FittedModel(beta, b0, lc) 
end

function fit(x::AbstractMatrix, y::AbstractVector; lambda_choice=:min, k = 10, alpha = 1.0)
    cv = cross_validate(x, y, k=k, alpha = alpha)
    lc = lambda_choice == :min ? cv.lambda_min : cv.lambda_1se
    id = findfirst(cv.lambda .≈ lc)
    beta = cv.path.beta[:, id]
    b0 = cv.path.intercept[id]
    return FittedModel(beta, b0, lc)
end

function predict(model::FittedModel, data::AbstractVector)
    return model.intercept + dot(data, model.beta)
end

function predict(path::GLMNetPath, data::AbstractVector)
    return path.intercept .+ path.beta' * data
end

end
