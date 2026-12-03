clc;
clear;
close all;


x = 0.1 : 1/22 : 1;
d = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x)) / 2;%desired function

plot(x,d, 'b');
hold on;


c1 = 0.2;
r1 = 0.155;

c2 = 0.9;
r2 = 0.154;

w1=rand(1);
w2=rand(1);
w0=rand(1);

eta=0.025;

for j=1:50000
    for i=1:length(x)
        phi1= exp(-((x(i)-c1)^2)/(2*r1^2));%RBF1
        phi2= exp(-((x(i)-c2)^2)/(2*r2^2));%RBF2

        v= w1*phi1 + w2*phi2 +w0;%weighted sum of output layer
        y=v;% activation function

        e= d(i)-y;
        
        %calculating gradients
        delta_w1 = e*phi1;
        delta_w2 = e*phi2;
        delta_w0 = e;

        delta_c1 = e*w1*phi1*((x(i)-c1)/r1^2);
        delta_c2 = e*w2*phi2*((x(i)-c2)/r2^2);

        delta_r1 = e*w1*phi1*((x(i)-c1)^2/r1^3);
        delta_r2 = e*w2*phi2*((x(i)-c2)^2/r2^3);


        w1=w1+ eta*delta_w1;
        w2=w2+ eta*delta_w2;
        w0=w0+ eta*delta_w0;

        c1 = c1 + eta*delta_c1;
        c2 = c2 + eta*delta_c2;
        
        r1=r1+eta*delta_r1;
        r2=r2+eta*delta_r2;



    end
end


%Testing out model
x_n = 0.1 : 1/52 : 1;
y_new = zeros(size(x_n));

for i = 1:length(x_n)

    % Gaussian RBF hidden layer outputs
    phi1 = exp(-((x_n(i)-c1)^2)/(2*r1^2));
    phi2 = exp(-((x_n(i)-c2)^2)/(2*r2^2));

    % Weighted sum of output layer
    v = phi1*w1 + phi2*w2 + w0;

    % Activation function of output layer
    y = v;

    % Output
    y_new(i) = y;

end

%% Plotting the results

plot(x_n,y_new, 'r');

legend('Target output','RBF network output');
xlabel('Input x');
ylabel('Output');
title('Lab 3 - RBF Network Approximation');
grid on;