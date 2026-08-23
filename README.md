# Inference Engine


## Prerequisite

use your distros package manager to install the dependencies like dnf, apt etc
```bash
# for fedora direct install:
sudo dnf install vulkan-loader vulkan-loader-devel vulkan-tools vulkan-validation-layers vulkan-validation-layers-devel mesa-vulkan-drivers mesa-vulkan-drivers.i686 glslc glm-devel glfw-devel blis-openmp blis-openmp-devel
```
or alternatively run this command in project root to get dependencies
```bash
# for fedora installation:
sudo dnf install $(cat fedora-requirements.txt)

# for ubuntu installation:
sudo dpkg --add-architecture i386
sudo apt update
sudo apt install $(cat ubuntu-requirements.txt)

# for debian arm installation:
# 1. Add the Debian Backports repository safely
echo "deb http://deb.debian.org/debian bookworm-backports main contrib non-free non-free-firmware" | sudo tee /etc/apt/sources.list.d/backports.list
# 2. Update the package cache
sudo apt update
# 3. Install your standard tools and libraries from the main repo
xargs -a debian-arm-requirements.txt sudo apt install -y
# 4. Explicitly install the modern Vulkan drivers from Backports
sudo apt install -t bookworm-backports mesa-vulkan-drivers -y

# use if needed for mali devices export PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1
```
## Implemented Kernels
list of all kernels implemented and optimized for speed and performance

## Softmax
- used bli_dinvscalv function and plain loop to compute softmax of input x and outputs y in result
  
## Self Attention
- It includes the masking flag and is implemented without any if conditions eliminating branching in code

## Multi Attention
- This kernal is generic one, i.e. can be used for Multi Head Attention and Grouped Query attention.
- We have 2 parameters q_h for number of query heads and kv_h for number of K,V heads
- If q_h = kv_h, that means multi head attention otherwise grouped query attention
- This is implemented using mathematical calculations without ifs
  
## LayerNorm
- Benchmarked both implementation, blis vs plain c
- compared time of both approaches
- simple looping approach was around 3x faster so that implementation was used

## RMS Norm
- Benchmarked both implementation, blis vs plain c
- compared time of both approaches
- simple looping approach was around 2x faster so that implementation was used

## GELU
- calculate constants before loop
- in loop calculate output using formula and save it in output
  
## SILU
- plain c for loop with function computing output for each iterration
  
## RELU
- relu activation function implemented using masking to avoid branching and condition statements

## SIGMOID
- plain c for loop with function computing output for each iterration
  
## Testing approach
- For every kernal, load the c object file and matched the output with pytorch built-in functions
- Ran 1000 tests of random input for every kernal separately

## To Do List
- add asserts to validate inputs
- convert the independent loops into multi threading parallel processing
