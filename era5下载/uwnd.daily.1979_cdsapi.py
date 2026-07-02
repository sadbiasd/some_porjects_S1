import cdsapi
import xarray as xr

c = cdsapi.Client()

request_params = {
    'product_type': 'reanalysis',
    'format': 'netcdf',
    'variable': ['u_component_of_wind'],
    'pressure_level': [
        '10', '20', '30',
        '50', '70', '100',
        '150', '200', '250',
        '300', '400', '500',
        '600', '700', '850',
        '925', '1000',
    ],
    'year':'yr','month':'mnth','day':'days',
    'time': [
        '00:00', '01:00', '02:00',
        '03:00', '04:00', '05:00',
        '06:00', '07:00', '08:00',
        '09:00', '10:00', '11:00',
        '12:00', '13:00', '14:00',
        '15:00', '16:00', '17:00',
        '18:00', '19:00', '20:00',
        '21:00', '22:00', '23:00',
    ]
}

output_filename = 'era5.uwnd.{yr}{mnth}{days}(copy).nc'
c.retrieve('reanalysis-era5-pressure-levels', request_params, output_filename)

data = xr.open_dataset(output_filename)

data_daily_mean = data.resample(valid_time='1D').mean()#

daily_mean_filename = 'era5.uwnd.{yr}{mnth}{days}.nc'
data_daily_mean.to_netcdf(daily_mean_filename)