
class DataConfig:
    data_name = ""
    root_dir = ""
    label_transform = "norm"
    def get_data_config(self, data_name):
        self.data_name = data_name
        if data_name == 'LEVIR-CD':
            self.root_dir = 'checkpoints/LEVIR-CD'
        elif data_name == 'WHU-CD':
            self.root_dir = 'checkpoints/WHU-CD'
        elif data_name == 'DSIFN256':
            self.root_dir = 'checkpoints/DSIFN256'
        else:
            raise TypeError('%s has not defined' % data_name)
        return self


if __name__ == '__main__':
    data = DataConfig().get_data_config(data_name='LEVIR-CD')
    print(data.data_name)
    print(data.root_dir)
    print(data.label_transform)

