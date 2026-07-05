# Place in 8 kHz training data directory and run to concatenate wave files
# into one headerless training file
for i in */*.wav
do
sox $i -r 8000 -c 1 -t sw -
done > input.s16
