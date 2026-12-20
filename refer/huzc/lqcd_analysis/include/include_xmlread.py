import xml.etree.ElementTree as ET





class Xmltable():
    def ini_path(self,path):
        self.path = path
        self.tree = ET.parse(path)
        self.root = self.tree.getroot()
        return 0
    def print_element(self):
        def print_element_sub(element, indent=''):
            # Recursive function to print an element and its child elements
            # element = self.root
            print(f"{indent}<{element.tag}>")  # Print opening tag
            # Print element attributes
            for attr, value in element.attrib.items():
                print(f"{indent}  {attr}: {value}")
            # Print element text content
            if element.text:
                print(f"{indent}  {element.text.strip()}")
            # Recursively print child elements
            for child in element:
                print_element_sub(child, indent + '  ')
            print(f"{indent}</{element.tag}>")  # Print closing tag
            return 0
        print_element_sub(element = self.root)
        return 0

    def element_to_dir(self):

        def element_to_dir_sub(element):
            dir = {}

            if element.attrib:
                dir['attributes'] = element.attrib

            for child in element:
                child_dict = element_to_dir_sub(child)
                if child.tag not in dir:
                    dir[child.tag] = []

                dir[child.tag].append(child_dict)

            if element.text:
                text = element.text.strip()
                # dir = text
                # print(dir)
                if dir:
                    # dir['text'] = text
                    pass
                else:
                    dir = text
            return dir

        self.dir = element_to_dir_sub(self.root)
        return 0

    def dir_split(self):
        # print(self.dir)
        def dir2list(dir0):
            keys = list(dir0.keys())
            for k in keys:
                if isinstance(dir0[k],list):
                    if len(dir0[k]) == 1:
                        # print(dir0[k][0])
                        a= dir0[k][0]
                        if isinstance(a,dict):
                            dir0[k] = dir2list(a)
                        else:
                            dir0[k] = a.split()
                            if len(dir0[k])==1:
                                dir0[k] = a.split()[0]
                    else:
                        for i in range(len(dir0[k])):
                            if isinstance(dir0[k][i],dict):
                                dir0[k][i] = dir2list(dir0[k][i])
                            else:
                                if isinstance(dir0[k][i],dict):
                                    dir0[k][i] = dir2list(dir0[k][i])
                                else:
                                    dir0[k][i]=dir0[k][i].split() if (len(dir0[k][i].split())>1) else dir0[k][i]
                elif k=='text':
                     pass
                else:
                    raise TypeError
            return dir0
        self.dir = dir2list(self.dir)
        return 0


def xml_func2excute(name_func):
    from include.distillation.include_read_peram import read_peram
    if name_func=="read_peram":
        return read_peram













    # def dir_split(self):
    #     keys = list(self.dir.keys())
    #     for k in keys:
    #         # print(str(type(self.dir[k])))
    #         if str(type(self.dir[k]))=="<class 'list'>":
    #             if (len(self.dir[k])==1):
    #                 self.dir[k] = self.dir[k][0].split()
    #             else:
    #                 for i in range(len(self.dir[k])):
    #                     self.dir[k][i] = self.dir[k][i].split()
    #     return 0


# tree = ET.parse('example.xml')
# root = tree.getroot()
# print_element(root)
# xml_dict = element_to_dict(root)
# print(xml_dict)
