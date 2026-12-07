function make_insar_data(track,npt,Nmin,Nmax,varargin)
% downsample the insar data
% the data_list should be in the form: 
% path to data_file : number of points sampled : data type [weight]
% the script could apply uniform or quad-tree sampling based on curvature
% the varargin options:
% XY origin of UTM: lon_eq/lat_eq
% the option of sampling stretagy: uniform / quadtree?

iint = 0 ;
%% read varargin values and assembly
if ~isempty(varargin)
    for CC = 1:floor(length(varargin)/2)
        try
            switch lower(varargin{CC*2-1})
                case 'method'
                    METHOD = varargin{CC*2};
                case 'lonc'
                    lon_eq = varargin{CC*2};
                case 'latc'
                    lat_eq = varargin{CC*2};
                case 'fault'
                    fault_file = varargin{CC*2};
                case 'ref_lon'
                    ref_lon = varargin{CC*2};
            end
        catch
            error('Unrecognized Keyword');
        end
    end
end
if strcmp(METHOD,'quadtree')
    grd_file = 'los_clean_detrend.grd';
    file_suffix = 'low';
else
    grd_file = 'unwrap_clean_sample.grd';
    Nmax = Nmin;       % to force uniform sampling
    iint = '_uniform';
    file_suffix = 'uniform';
end

%% Do sampling
% sigma=zeros(ntrack,1);
% L=zeros(ntrack,1);
% [xo,yo] = utm2ll(lon_eq,lat_eq,0,1);
[xo,yo] = ll2xy(lon_eq,lat_eq,ref_lon);
for k=1:numel(track)
    this_track=track{k};
    [x1,y1,z1]=grdread2([this_track,'/',grd_file]);  % all data in CM unit
    xin=x1;
    yin=y1;
    losin=z1;

%    los_noise=los_this_track_new(indx_out); %pixels used to estimate the covariance
%    [rr{k},vv{k},this_sig,this_L]=get_insar_varigram(xnoise,ynoise,double(los_noise),100,50e3,1000,2e6);
%    rnoise=rr{k};
%    vnoise=vv{k};
%    sigma(k)=this_sig;
%    L(k)=this_L;

%    xx=0:100:50e3;
%    yy=this_sig*exp(-xx/this_L);
%    hf=figure;
% %   set(hf,'visible','off')
%    plot(rnoise/1000,vnoise,'.','MarkerSize',10)
%    hold on
%    plot(xx/1000,yy,'r-','LineWidth',2);
%    xlabel('Distance (km)');
%    ylabel('Variance (cm^2)');
%    grid on
%    saveas(hf,[this_track,'/','los_variance'],'eps2c');
    
    this_npt=npt(k);
    
    [~,~,zdem] = grdread2([this_track,'/dem.grd']);
    demin = zdem;
    clear xdem ydem
    
    % make sure the grid size of looking angle same with phase (without multi-looking)
    [~,~,ze]=grdread2([this_track,'/look_e.grd']);
    [~,~,zn]=grdread2([this_track,'/look_n.grd']);
    [~,~,zu]=grdread2([this_track,'/look_u.grd']);
    ein=ze;
    nin=zn;
    uin=zu;
    clear x1 y1 ze zn zu
%
%     [lon_out,lat_out,los_out]=multi_look(x1,y1,los_this_track_new,5,5);
%     [lon_out,lat_out,ze_out]=multi_look(x2,y2,ze,5,5);    
%     [lon_out,lat_out,zn_out]=multi_look(x3,y3,zn,5,5);    
%     [lon_out,lat_out,zu_out]=multi_look(x4,y4,zu,5,5);    
%
%     grdwrite2(lon_out,lat_out,los_out,[this_track,'/los_ll_low.grd']);
%     grdwrite2(lon_out,lat_out,ze_out,[this_track,'/look_e_low.grd']);
%     grdwrite2(lon_out,lat_out,zn_out,[this_track,'/look_n_low.grd']);
%     grdwrite2(lon_out,lat_out,zu_out,[this_track,'/look_u_low.grd']);  
%  
   grdwrite2(xin,yin,losin,[this_track,'/los_ll_',file_suffix,'.grd']);
   grdwrite2(xin,yin,ein,[this_track,'/look_e_',file_suffix,'.grd']); 
   grdwrite2(xin,yin,nin,[this_track,'/look_n_',file_suffix,'.grd']);
   grdwrite2(xin,yin,uin,[this_track,'/look_u_',file_suffix,'.grd']);
   grdwrite2(xin,yin,demin,[this_track,'/dem_',file_suffix,'.grd']);

   % the resolution of geocoded insar data is about 100 meters
   
   [xout,yout,zout,~,rms_out,xx1,xx2,yy1,yy2]=make_insar_downsample(xin,yin,losin,this_npt,Nmin(k),Nmax(k),'mean');
%    [xutm_sar,yutm_sar] = utm2ll(xout,yout,0,1);
   [xutm_sar,yutm_sar] = ll2xy(xout,yout,ref_lon);
   xsar=xutm_sar-xo;
   ysar=yutm_sar-yo; 
%    covd = calc_insar_cov(xsar,ysar,this_sig,this_L);
%   
   [~,~,ve]=make_look_downsample(xin,yin,ein,xout,yout,xx1,xx2,yy1,yy2);
   [~,~,vn]=make_look_downsample(xin,yin,nin,xout,yout,xx1,xx2,yy1,yy2);
   [~,~,vz]=make_look_downsample(xin,yin,uin,xout,yout,xx1,xx2,yy1,yy2);
   [~,~,dem_out]=make_look_downsample(xin,yin,demin,xout,yout,xx1,xx2,yy1,yy2);
   
   sampled_insar_data=double([xsar,ysar,zout,ve,vn,vz]);     % save the downsampled insar data
   save([this_track,'/los_samp',num2str(iint),'.mat'],'sampled_insar_data','rms_out','dem_out');
   
   [h0,~,~]=plot_insar_sample_new(xin,yin,losin,zout,xx1,xx2,yy1,yy2,'fault',fault_file); 
   % set(h0,'PaperPositionMode','auto');
   % set(h0,'visible','off');
   saveas(h0,[this_track,'/','los_samp',num2str(iint)],'epsc');
end